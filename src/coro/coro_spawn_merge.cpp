#include "coro_spawn_internal.h"

#include <algorithm>
#include <utility>

#include <luisa/ast/coro_suspend.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/algorithm.h>
#include <luisa/core/stl/format.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/constant.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/metadata/signature_constraint.h>
#include <luisa/xir/passes/coro_cfg_distill.h>
#include <luisa/xir/undefined.h>

namespace luisa::compute::detail {

xir::Value *XIRModuleCloneContext::resolve_global_value(const xir::Value *v) noexcept {
    if (v == nullptr) { return nullptr; }
    if (dst_module == src_module) { return const_cast<xir::Value *>(v); }
    switch (v->derived_value_tag()) {
        case xir::DerivedValueTag::CONSTANT: {
            auto *c = static_cast<const xir::Constant *>(v);
            if (auto it = const_map.find(c); it != const_map.end()) { return it->second; }
            auto *nc = dst_module->create_constant(c->type(), c->data());
            const_map.emplace(c, nc);
            return nc;
        }
        case xir::DerivedValueTag::UNDEFINED: {
            auto *u = static_cast<const xir::Undefined *>(v);
            if (auto it = undef_map.find(u); it != undef_map.end()) { return it->second; }
            auto *nu = dst_module->create_undefined(u->type());
            undef_map.emplace(u, nu);
            return nu;
        }
        case xir::DerivedValueTag::SPECIAL_REGISTER: {
            auto tag = static_cast<const xir::SpecialRegister *>(v)->derived_special_register_tag();
            if (auto it = sreg_map.find(tag); it != sreg_map.end()) { return it->second; }
            auto *ns = dst_module->create_special_register(tag);
            sreg_map.emplace(tag, ns);
            return ns;
        }
        case xir::DerivedValueTag::FUNCTION:
            return get_or_clone_function(static_cast<const xir::Function *>(v));
        default:
            return nullptr;
    }
}

xir::Value *LocalCloneResolver::resolve(const xir::Value *value) noexcept {
    if (value == nullptr) { return nullptr; }
    if (auto it = value_map.find(value); it != value_map.end()) { return it->second; }
    if (auto *g = ctx->resolve_global_value(value)) { return g; }
    LUISA_ERROR_WITH_LOCATION(
        "Unresolved value in XIR cloning (tag={}).",
        static_cast<uint32_t>(value->derived_value_tag()));
}

void clone_block_instructions_with_remap(
    XIRModuleCloneContext &ctx,
    LocalCloneResolver &resolver,
    xir::FunctionDefinition *dst_fn,
    const xir::FunctionDefinition *src_fn,
    xir::BasicBlock *dst_entry_bb,
    xir::BasicBlock *return_target_bb,
    luisa::span<xir::Value *const> arg_replacements,
    bool clone_allocas_to_body_head) noexcept {
    size_t ai = 0u;
    for (auto *arg : src_fn->arguments()) {
        LUISA_ASSERT(ai < arg_replacements.size(), "Argument replacement count mismatch.");
        resolver.value_map.emplace(arg, arg_replacements[ai++]);
    }

    auto blocks = collect_all_blocks_rpo(const_cast<xir::FunctionDefinition *>(src_fn));
    for (auto *bb : src_fn->basic_blocks()) {
        if (bb == src_fn->body_block()) {
            resolver.value_map.emplace(bb, dst_entry_bb);
        } else {
            auto *nbb = dst_fn->create_basic_block();
            if (auto n = bb->name()) { nbb->set_name(*n); }
            resolver.value_map.emplace(bb, nbb);
        }
    }

    luisa::unordered_map<uint32_t, uint32_t> local_token_remap;
    if (ctx.remap_cloned_coro_tokens && ctx.token_allocator != nullptr) {
        for (auto *bb : blocks) {
            for (auto *inst : bb->instructions()) {
                if (inst->isa<xir::CoroSuspendInst>()) {
                    auto old_tok = static_cast<const xir::CoroSuspendInst *>(inst)->token();
                    if (local_token_remap.find(old_tok) == local_token_remap.end()) {
                        local_token_remap.emplace(old_tok, ctx.token_allocator->allocate());
                    }
                }
            }
        }
    }

    xir::XIRBuilder alloca_b;
    alloca_b.set_insertion_point(dst_fn->body_block()->instructions().head_sentinel());
    for (auto *bb : blocks) {
        for (auto *inst : bb->instructions()) {
            if (!inst->isa<xir::AllocaInst>()) { continue; }
            if (clone_allocas_to_body_head) {
                auto *cloned = static_cast<xir::AllocaInst *>(inst->clone_with_metadata(alloca_b, resolver));
                resolver.value_map.emplace(inst, cloned);
            }
        }
    }

    for (auto *src_bb : blocks) {
        auto *dst_bb = static_cast<xir::BasicBlock *>(resolver.value_map.at(src_bb));
        xir::XIRBuilder b;
        b.set_insertion_point(dst_bb);
        for (auto *inst : src_bb->instructions()) {
            if (inst->isa<xir::AllocaInst>()) {
                if (!clone_allocas_to_body_head) {
                    auto *cloned = inst->clone_with_metadata(b, resolver);
                    resolver.value_map.emplace(inst, cloned);
                }
                continue;
            }
            if (inst->isa<xir::ReturnInst>()) {
                if (return_target_bb != nullptr) {
                    b.br(return_target_bb);
                } else {
                    auto *cloned = inst->clone_with_metadata(b, resolver);
                    resolver.value_map.emplace(inst, cloned);
                }
                continue;
            }
            if (inst->isa<xir::CoroSuspendInst>() && !local_token_remap.empty()) {
                auto *sp = static_cast<const xir::CoroSuspendInst *>(inst);
                auto it = local_token_remap.find(sp->token());
                uint32_t tok = it != local_token_remap.end() ? it->second : sp->token();
                luisa::vector<xir::Value *> ex_vals;
                ex_vals.reserve(sp->frame_export_count());
                for (size_t i = 0u; i < sp->frame_export_count(); ++i) {
                    ex_vals.emplace_back(resolver.resolve(sp->frame_export_value(i)));
                }
                luisa::vector<CoroSuspendExtensionPtr> exts;
                exts.reserve(sp->extensions().size());
                for (auto &&e : sp->extensions()) { exts.emplace_back(e->clone()); }
                luisa::vector<xir::Value *> bind_vals;
                bind_vals.reserve(sp->extension_binding_value_count());
                for (size_t i = 0u; i < sp->extension_binding_value_count(); ++i) {
                    bind_vals.emplace_back(resolver.resolve(sp->extension_binding_value(i)));
                }
                luisa::vector<xir::Value *> bridge_vals;
                bridge_vals.reserve(sp->bridge_slot_count());
                for (size_t i = 0u; i < sp->bridge_slot_count(); ++i) {
                    bridge_vals.emplace_back(resolver.resolve(sp->bridge_slot_value(i)));
                }
                auto *cloned = b.coro_suspend(
                    tok, luisa::string{sp->name()}, resolver.resolve(sp->frame()),
                    sp->frame_export_names(), ex_vals, std::move(exts), bind_vals,
                    sp->bridge_slot_accesses(), bridge_vals);
                for (auto *md : sp->metadata_list()) { cloned->metadata_list().push_front(md->clone()); }
                resolver.value_map.emplace(inst, cloned);
                continue;
            }
            if (inst->isa<xir::CoroResumeInst>() && !local_token_remap.empty()) {
                auto *rs = static_cast<const xir::CoroResumeInst *>(inst);
                auto it = local_token_remap.find(rs->token());
                uint32_t tok = it != local_token_remap.end() ? it->second : rs->token();
                auto *cloned = b.coro_resume(tok, resolver.resolve(rs->frame()));
                for (auto *md : rs->metadata_list()) { cloned->metadata_list().push_front(md->clone()); }
                resolver.value_map.emplace(inst, cloned);
                continue;
            }
            auto *cloned = inst->clone_with_metadata(b, resolver);
            resolver.value_map.emplace(inst, cloned);
        }
    }
}

xir::Function *XIRModuleCloneContext::get_or_clone_function(const xir::Function *src_fn) noexcept {
    if (src_fn == nullptr) { return nullptr; }
    if (dst_module == src_module) { return const_cast<xir::Function *>(src_fn); }
    if (auto it = func_map.find(src_fn); it != func_map.end()) { return it->second; }

    if (src_fn->isa<xir::ExternalFunction>()) {
        auto *ext = dst_module->create_external_function(src_fn->type());
        if (auto n = src_fn->name()) { ext->set_name(*n); }
        for (auto *arg : src_fn->arguments()) {
            auto *na = ext->create_argument(arg->type(), arg->is_reference());
            if (auto an = arg->name()) { na->set_name(*an); }
        }
        for (auto *md : src_fn->metadata_list()) { ext->metadata_list().push_front(md->clone()); }
        func_map.emplace(src_fn, ext);
        return ext;
    }

    auto *src_def = src_fn->definition();
    auto *dst_fn = dst_module->create_callable(src_fn->type());
    func_map.emplace(src_fn, dst_fn);
    if (auto n = src_fn->name()) { dst_fn->set_name(*n); }
    for (auto *md : src_fn->metadata_list()) {
        dst_fn->metadata_list().push_front(md->clone());
    }
    luisa::vector<xir::Value *> arg_vals;
    arg_vals.reserve(src_fn->arguments().count_size());
    for (auto *arg : src_fn->arguments()) {
        auto *na = dst_fn->create_argument(arg->type(), arg->is_reference());
        if (auto an = arg->name()) { na->set_name(*an); }
        for (auto *md : arg->metadata_list()) { na->metadata_list().push_front(md->clone()); }
        arg_vals.emplace_back(na);
    }
    if (src_def != nullptr && src_def->body_block() != nullptr) {
        auto *dst_body = dst_fn->create_body_block();
        LocalCloneResolver r;
        r.ctx = this;
        clone_block_instructions_with_remap(
            *this, r, dst_fn, src_def, dst_body, nullptr, arg_vals, false);
    }
    return dst_fn;
}

xir::CoroSuspendInst *clone_suspend_with_token(
    xir::CoroSuspendInst *sp,
    uint32_t new_token) noexcept {
    xir::XIRBuilder b;
    b.set_insertion_point(sp->prev());
    luisa::vector<xir::Value *> ex_vals;
    ex_vals.reserve(sp->frame_export_count());
    for (size_t i = 0u; i < sp->frame_export_count(); ++i) {
        ex_vals.emplace_back(sp->frame_export_value(i));
    }
    luisa::vector<CoroSuspendExtensionPtr> exts;
    exts.reserve(sp->extensions().size());
    for (auto &&e : sp->extensions()) { exts.emplace_back(e->clone()); }
    luisa::vector<xir::Value *> bind_vals;
    bind_vals.reserve(sp->extension_binding_value_count());
    for (size_t i = 0u; i < sp->extension_binding_value_count(); ++i) {
        bind_vals.emplace_back(sp->extension_binding_value(i));
    }
    luisa::vector<xir::Value *> bridge_vals;
    bridge_vals.reserve(sp->bridge_slot_count());
    for (size_t i = 0u; i < sp->bridge_slot_count(); ++i) {
        bridge_vals.emplace_back(sp->bridge_slot_value(i));
    }
    auto *ns = b.coro_suspend(
        new_token, luisa::string{sp->name()}, sp->frame(),
        sp->frame_export_names(), ex_vals, std::move(exts), bind_vals,
        sp->bridge_slot_accesses(), bridge_vals);
    for (auto *md : sp->metadata_list()) { ns->metadata_list().push_front(md->clone()); }
    sp->set_operands({});
    sp->remove_self();
    return ns;
}

xir::CoroResumeInst *clone_resume_with_token(
    xir::CoroResumeInst *rs,
    uint32_t new_token) noexcept {
    xir::XIRBuilder b;
    b.set_insertion_point(rs->prev());
    auto *nr = b.coro_resume(new_token, rs->frame());
    for (auto *md : rs->metadata_list()) { nr->metadata_list().push_front(md->clone()); }
    rs->set_operands({});
    rs->remove_self();
    return nr;
}

void erase_spawn_helpers_and_dead_callables(
    xir::Module *module,
    xir::Function *root_func) noexcept {
    luisa::unordered_set<xir::Function *> helpers;
    for (auto *f : module->function_list()) {
        if (is_spawn_helper_function(f)) {
            helpers.emplace(f);
        }
    }
    if (helpers.empty()) { return; }

    for (auto *h : helpers) {
        if (auto *def = h->definition()) {
            for (auto *bb : def->basic_blocks()) {
                for (auto *inst : bb->instructions()) {
                    inst->set_operands({});
                }
            }
        }
    }
    luisa::vector<xir::Function *> helper_list{helpers.begin(), helpers.end()};
    for (auto *h : helper_list) {
        LUISA_ASSERT(h->use_list().empty(),
                     "Spawn helper '{}' still has remaining uses after lowering.",
                     h->name().value_or(""));
        h->remove_self();
    }

    luisa::unordered_set<xir::Function *> reachable;
    luisa::vector<xir::Function *> work{root_func};
    while (!work.empty()) {
        auto *f = work.back();
        work.pop_back();
        if (!reachable.emplace(f).second) { continue; }
        if (auto *def = f->definition()) {
            for (auto *bb : def->basic_blocks()) {
                for (auto *inst : bb->instructions()) {
                    for (auto *u : inst->operand_uses()) {
                        if (auto *v = u->value(); v != nullptr && v->isa<xir::Function>()) {
                            work.emplace_back(static_cast<xir::Function *>(v));
                        }
                    }
                }
            }
        }
    }
    for (;;) {
        xir::Function *to_remove = nullptr;
        for (auto *f : module->function_list()) {
            if (f == root_func || !f->isa<xir::CallableFunction>() || reachable.contains(f)) {
                continue;
            }
            if (f->find_metadata<xir::SignatureConstraintMD>() != nullptr) { continue; }
            if (f->use_list().empty()) {
                to_remove = f;
                break;
            }
        }
        if (to_remove == nullptr) { break; }
        to_remove->remove_self();
    }
}

namespace {

[[nodiscard]] size_t resolve_dedicated_alloca_field(
    const xir::CoroCfgDistillResult &cfg,
    const xir::AllocaInst *alloca,
    luisa::string_view context_label) noexcept {
    LUISA_ASSERT(alloca != nullptr,
                 "Null bridge alloca when resolving '{}'.", context_label);
    size_t matched_field = static_cast<size_t>(-1);
    for (const auto &fv : cfg.frame_values) {
        if (fv.value != alloca) { continue; }
        LUISA_ASSERT(fv.access_chain.empty() && !fv.bit_offset.has_value(),
                     "Dedicated bridge scalar '{}' must map to a single un-packed frame field.",
                     context_label);
        const size_t field = CoroFrameDesc::reserved_field_count + fv.slot;
        LUISA_ASSERT(matched_field == static_cast<size_t>(-1) || matched_field == field,
                     "Dedicated bridge scalar '{}' mapped to multiple frame fields.",
                     context_label);
        matched_field = field;
    }
    LUISA_ASSERT(matched_field != static_cast<size_t>(-1),
                 "Dedicated bridge alloca '{}' was not materialized in CoroCfgDistillResult.",
                 context_label);
    return matched_field;
}

[[nodiscard]] std::pair<size_t, size_t> resolve_suspend_edge_scopes(
    const xir::CoroCfgDistillResult &cfg,
    uint32_t token,
    luisa::string_view context_label) noexcept {
    for (const auto &te : cfg.transition_edges) {
        if (te.is_suspend && te.token == token) {
            return {te.from_scope, te.to_scope};
        }
    }
    LUISA_ERROR_WITH_LOCATION(
        "Missing distilled suspend transition for token {} ('{}').",
        token, context_label);
}

}// namespace

void coro_spawn_resolve_domain_slots(
    DomainSpawnLoweringResult &parent_sites,
    LoweredJobPlan *owner_job_plan,
    const xir::CoroCfgDistillResult &cfg) noexcept {
    if (owner_job_plan != nullptr) {
        auto &jp = *owner_job_plan;
        auto [ce_from, ce_to] = resolve_suspend_edge_scopes(
            cfg, jp.child_entry_token, jp.child_entry_suspend_name);
        static_cast<void>(ce_from);
        jp.child_entry_to_node_index = ce_to;
        if (jp.is_joined) {
            jp.parent_slot_field = resolve_dedicated_alloca_field(
                cfg, jp.parent_slot_alloca, "parent_slot");
            auto [cj_from, cj_to] = resolve_suspend_edge_scopes(
                cfg, jp.child_exit_token, jp.child_join_suspend_name);
            static_cast<void>(cj_from);
            jp.child_exit_to_node_index = cj_to;
        }
        for (auto &fb : jp.shared_read_bindings) {
            fb.child_field_index = resolve_dedicated_alloca_field(
                cfg, fb.child_alloca, fb.logical_name);
        }
        for (auto &fb : jp.seed_bindings) {
            fb.child_field_index = resolve_dedicated_alloca_field(
                cfg, fb.child_alloca, fb.logical_name);
        }
        for (auto &fb : jp.writeback_bindings) {
            fb.child_field_index = resolve_dedicated_alloca_field(
                cfg, fb.child_alloca, fb.logical_name);
        }
    }
    for (auto &ls : parent_sites.sites) {
        auto [admit_from, admit_to] = resolve_suspend_edge_scopes(
            cfg, ls.spawn_token, ls.admit_suspend_name);
        ls.admit_from_node_index = admit_from;
        ls.admit_to_node_index = admit_to;
        if (ls.has_stolen_job) {
            auto [join_from, join_to] = resolve_suspend_edge_scopes(
                cfg, ls.join_token, ls.join_suspend_name);
            ls.join_from_node_index = join_from;
            ls.join_to_node_index = join_to;
        } else {
            ls.join_from_node_index = admit_from;
            ls.join_to_node_index = admit_to;
        }
        ls.join_counter_field = resolve_dedicated_alloca_field(
            cfg, ls.join_counter_alloca, "join_counter");
        for (auto &lj : ls.jobs) {
            for (auto &fb : lj.shared_read_bindings) {
                fb.parent_field_index = resolve_dedicated_alloca_field(
                    cfg, fb.parent_alloca, fb.logical_name);
            }
            for (auto &fb : lj.seed_bindings) {
                fb.parent_field_index = resolve_dedicated_alloca_field(
                    cfg, fb.parent_alloca, fb.logical_name);
            }
            for (auto &fb : lj.writeback_bindings) {
                fb.parent_field_index = resolve_dedicated_alloca_field(
                    cfg, fb.parent_alloca, fb.logical_name);
            }
        }
    }
}

MergedSpawnDomainsResult coro_spawn_finalize_and_merge(
    luisa::vector<CompiledCoroDomainData> &domains,
    SpawnTokenAllocator &token_allocator) noexcept {

    MergedSpawnDomainsResult out;
    LUISA_ASSERT(!domains.empty(), "Expected at least root domain 0.");

    const size_t num_domains = domains.size();
    luisa::vector<size_t> domain_node_offset(num_domains, 0u);
    luisa::vector<uint32_t> child_prologue_tokens(num_domains, 0u);
    size_t total_nodes = 0u;
    for (size_t d = 0u; d < num_domains; ++d) {
        domain_node_offset[d] = total_nodes;
        total_nodes += domains[d].graph.node_count();
        if (d > 0u) {
            child_prologue_tokens[d] = token_allocator.allocate();
        }
    }

    luisa::vector<coro::CoroGraph::FrameDomain> dst_domains;
    luisa::vector<coro::CoroGraph::Node> dst_nodes;
    luisa::vector<coro::CoroGraph::Edge> dst_edges;
    luisa::vector<coro::CoroGraph::Boundary> dst_boundaries;
    luisa::vector<coro::CoroGraph::SpawnEdge> dst_spawn_edges;
    luisa::vector<coro::CoroGraph::JoinEdge> dst_join_edges;
    dst_domains.reserve(num_domains);
    dst_nodes.reserve(total_nodes);

    out.continuation_definitions.reserve(total_nodes);
    out.trigger_tokens.reserve(total_nodes);
    out.subroutine_source_argument_indices.reserve(total_nodes);

    luisa::vector<luisa::string> domain_names(num_domains);
    luisa::vector<uint32_t> domain_child_exit_token(num_domains, 0u);
    domain_names[0] = "root";
    for (size_t d = 0u; d < num_domains; ++d) {
        for (auto &ls : domains[d].spawn_lowering.sites) {
            for (auto &lj : ls.jobs) {
                if (lj.child_domain_id < num_domains) {
                    domain_names[lj.child_domain_id] = lj.domain_name;
                    if (lj.is_joined) {
                        domain_child_exit_token[lj.child_domain_id] = lj.child_exit_token;
                    }
                }
            }
        }
    }

    for (size_t d = 0u; d < num_domains; ++d) {
        auto &dom = domains[d];
        auto &fd = dst_domains.emplace_back();
        fd.domain_id = d;
        fd.depth = dom.depth;
        fd.entry_node_index = domain_node_offset[d];
        fd.name = domain_names[d];
        fd.frame_desc = dom.frame_desc;

        const size_t offset = domain_node_offset[d];
        const size_t local_count = dom.graph.node_count();
        const uint32_t exit_tok = domain_child_exit_token[d];

        for (size_t li = 0u; li < local_count; ++li) {
            auto node = dom.graph.node(li);
            node.index = offset + li;
            node.domain_id = d;
            node.depth = dom.depth;
            if (d > 0u && li == 0u) {
                node.role = coro::CoroGraph::Node::Role::child_prologue;
                node.token = child_prologue_tokens[d];
                node.name = luisa::format("{}.prologue", domain_names[d]);
            } else if (d > 0u && exit_tok != 0u && node.token == exit_tok) {
                node.role = coro::CoroGraph::Node::Role::child_join_exit;
                node.is_terminal = true;
            } else {
                node.role = coro::CoroGraph::Node::Role::continuation;
            }
            for (auto &t : node.targets) { t += offset; }
            dst_nodes.emplace_back(std::move(node));

            out.continuation_definitions.emplace_back(dom.continuation_definitions[li]);
            out.trigger_tokens.emplace_back(static_cast<uint32_t>(dst_nodes.back().token));
            out.subroutine_source_argument_indices.emplace_back(
                dom.subroutine_source_argument_indices[li]);
        }

        for (auto &e : dom.graph.edges()) {
            auto edge = e;
            edge.from_index += offset;
            edge.to_index += offset;
            dst_edges.emplace_back(std::move(edge));
        }

        for (auto &b : dom.graph.boundaries()) {
            coro::CoroGraph::Boundary copy;
            copy.index = dst_boundaries.size();
            copy.from_index = b.from_index + offset;
            copy.to_index = b.to_index + offset;
            copy.token = b.token;
            copy.extensions.reserve(b.extensions.size());
            for (auto &ext : b.extensions) {
                copy.extensions.emplace_back(ext == nullptr ? nullptr : ext->clone());
            }
            copy.bindings = b.bindings;
            copy.source_store = b.source_store;
            copy.target_live = b.target_live;
            copy.stages = b.stages;
            dst_boundaries.emplace_back(std::move(copy));
        }
    }

    for (size_t d = 0u; d < num_domains; ++d) {
        auto &dom = domains[d];
        const size_t p_offset = domain_node_offset[d];
        for (auto &ls : dom.spawn_lowering.sites) {
            auto &se = dst_spawn_edges.emplace_back();
            se.site_index = ls.site_index;
            se.name = ls.spawn_name;
            se.parent_domain_id = d;
            se.depth = dom.depth;
            se.spawn_token = ls.spawn_token;
            se.is_joined = ls.is_joined;
            se.has_stolen_job = ls.has_stolen_job;
            se.from_node_index = p_offset + ls.admit_from_node_index;

            if (ls.has_stolen_job) {
                se.stolen_entry_token = ls.spawn_token;
                se.stolen_entry_node_index = p_offset + ls.admit_to_node_index;
                se.join_token = ls.join_token;
                se.join_wait_node_index = p_offset + ls.join_from_node_index;
                se.after_spawn_token = ls.join_token;
                se.after_spawn_node_index = p_offset + ls.join_to_node_index;
            } else {
                se.after_spawn_token = ls.spawn_token;
                se.after_spawn_node_index = p_offset + ls.admit_to_node_index;
            }
            se.join_counter_field = ls.join_counter_field;

            se.jobs.reserve(ls.jobs.size());
            for (auto &lj : ls.jobs) {
                const size_t cd = lj.child_domain_id;
                const size_t c_offset = domain_node_offset[cd];

                auto &jg = se.jobs.emplace_back();
                jg.job_index = lj.job_index;
                jg.child_domain_id = cd;
                jg.child_entry_token = lj.child_entry_token;
                jg.child_entry_node_index = c_offset + lj.child_entry_to_node_index;
                jg.name = lj.job_name;
                jg.is_joined = lj.is_joined;

                if (lj.is_joined) {
                    dst_domains[cd].parent_slot_field = lj.parent_slot_field;
                }

                auto map_fields = [](luisa::span<const LoweredFieldBinding> src,
                                     luisa::vector<coro::CoroGraph::SpawnFieldMapping> &dst) {
                    dst.reserve(src.size());
                    for (auto &fb : src) {
                        LUISA_ASSERT(fb.parent_field_index != static_cast<size_t>(-1) &&
                                         fb.child_field_index != static_cast<size_t>(-1),
                                     "Unresolved spawn bridge field '{}'.", fb.logical_name);
                        dst.emplace_back(coro::CoroGraph::SpawnFieldMapping{
                            .parent_field_index = fb.parent_field_index,
                            .child_field_index = fb.child_field_index,
                            .name = fb.logical_name,
                            .type = fb.logical_type,
                            .carrier_type = fb.carrier_type,
                            .widened_bool = fb.widened_bool,
                            .access_chain = fb.access_chain,
                            .bit_offset = luisa::nullopt});
                    }
                };

                map_fields(lj.shared_read_bindings, jg.shared_read_mappings);
                map_fields(lj.seed_bindings, jg.seed_mappings);

                if (lj.is_joined) {
                    auto &je = dst_join_edges.emplace_back();
                    je.site_index = ls.site_index;
                    je.job_index = lj.job_index;
                    je.child_domain_id = cd;
                    je.child_exit_token = lj.child_exit_token;
                    je.child_exit_node_index = c_offset + lj.child_exit_to_node_index;
                    je.parent_domain_id = d;
                    je.after_spawn_node_index = se.after_spawn_node_index;
                    je.after_spawn_token = se.after_spawn_token;
                    map_fields(lj.writeback_bindings, je.writeback_mappings);
                }
            }

            auto append_uniq = [](luisa::vector<size_t> &vec, size_t v) noexcept {
                if (std::find(vec.begin(), vec.end(), v) == vec.end()) {
                    vec.emplace_back(v);
                }
            };
            luisa::vector<size_t> parent_spawn_fields;
            if (se.join_counter_field) { parent_spawn_fields.emplace_back(*se.join_counter_field); }
            for (auto &jg : se.jobs) {
                for (auto &m : jg.shared_read_mappings) { append_uniq(parent_spawn_fields, m.parent_field_index); }
                for (auto &m : jg.seed_mappings) { append_uniq(parent_spawn_fields, m.parent_field_index); }
            }
            const size_t admit_target_idx = se.has_stolen_job ?
                                                *se.stolen_entry_node_index :
                                                se.after_spawn_node_index;
            auto &after_node = dst_nodes[se.after_spawn_node_index];
            luisa::vector<size_t> touched_from_nodes;
            append_uniq(touched_from_nodes, se.from_node_index);
            if (se.join_wait_node_index) {
                append_uniq(touched_from_nodes, *se.join_wait_node_index);
            }
            for (auto &e : dst_edges) {
                if (e.to_index != admit_target_idx && e.to_index != se.after_spawn_node_index) {
                    continue;
                }
                append_uniq(touched_from_nodes, e.from_index);
                for (size_t f : parent_spawn_fields) {
                    append_uniq(dst_nodes[e.from_index].output_fields, f);
                    append_uniq(e.store_fields, f);
                    if (e.to_index == se.after_spawn_node_index) {
                        append_uniq(e.load_fields, f);
                    }
                }
                luisa::sort(e.store_fields.begin(), e.store_fields.end());
                luisa::sort(e.load_fields.begin(), e.load_fields.end());
            }
            for (size_t f : parent_spawn_fields) {
                append_uniq(dst_nodes[se.from_node_index].output_fields, f);
                if (se.join_wait_node_index) {
                    append_uniq(dst_nodes[*se.join_wait_node_index].output_fields, f);
                }
                append_uniq(after_node.input_fields, f);
                append_uniq(after_node.relocation_fields, f);
            }
            for (size_t from_ni : touched_from_nodes) {
                luisa::sort(dst_nodes[from_ni].output_fields.begin(),
                            dst_nodes[from_ni].output_fields.end());
            }
            luisa::sort(after_node.input_fields.begin(), after_node.input_fields.end());
            luisa::sort(after_node.relocation_fields.begin(), after_node.relocation_fields.end());
        }
    }

    out.graph = coro::CoroGraph::assemble_multi_domain(
        domains[0].graph.call_graph(),
        std::move(dst_domains),
        std::move(dst_nodes),
        std::move(dst_edges),
        std::move(dst_boundaries),
        std::move(dst_spawn_edges),
        std::move(dst_join_edges));
    return out;
}

void coro_spawn_clone_domain_continuations_into_root_module(
    xir::Module *root_module,
    const CompiledCoroDomainData &domain,
    luisa::vector<const xir::FunctionDefinition *> &in_out_continuation_defs) noexcept {
    LUISA_ASSERT(root_module != nullptr && domain.module != nullptr,
                 "Invalid modules when consolidating multi-domain XIR.");
    XIRModuleCloneContext ctx{
        .src_module = domain.module.get(),
        .dst_module = root_module,
        .token_allocator = nullptr,
        .remap_cloned_coro_tokens = false};

    for (auto *src_def : domain.continuation_definitions) {
        LUISA_ASSERT(src_def != nullptr, "Null child continuation definition.");
        auto *cloned = ctx.get_or_clone_function(src_def);
        LUISA_ASSERT(cloned != nullptr && cloned->definition() != nullptr,
                     "Failed to clone child continuation into root module.");
        if (auto n = src_def->name()) {
            cloned->set_name(luisa::format("{}_d{}", *n, domain.domain_id));
        }
        in_out_continuation_defs.emplace_back(cloned->definition());
    }
}

}// namespace luisa::compute::detail
