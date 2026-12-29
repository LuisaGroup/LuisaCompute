#include "coro_spawn_internal.h"

#include <utility>

#include <luisa/ast/coro_suspend.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/format.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/metadata/coro_spawn.h>
#include <luisa/xir/passes/coro_call.h>
#include <luisa/xir/passes/destructure_cfg.h>

namespace luisa::compute::detail {

void SpawnTokenAllocator::reserve_existing_tokens(const xir::Module *module) noexcept {
    if (module == nullptr) { return; }
    for (auto *f : module->function_list()) {
        reserve_existing_tokens(f);
    }
}

void SpawnTokenAllocator::reserve_existing_tokens(const xir::Function *function) noexcept {
    if (function == nullptr) { return; }
    if (auto *def = function->definition()) {
        for (auto *bb : def->basic_blocks()) {
            for (auto *inst : bb->instructions()) {
                if (inst->isa<xir::CoroSuspendInst>()) {
                    reserve(static_cast<const xir::CoroSuspendInst *>(inst)->token());
                } else if (inst->isa<xir::CoroResumeInst>()) {
                    reserve(static_cast<const xir::CoroResumeInst *>(inst)->token());
                }
            }
        }
    }
}

void SpawnTokenAllocator::reserve(uint32_t token) noexcept {
    constexpr uint32_t kCoroTerminalToken = 0xFFFFFFFFu;
    if (token != 0u && token != kCoroTerminalToken) {
        _used.emplace(token);
    }
}

bool SpawnTokenAllocator::is_reserved(uint32_t token) const noexcept {
    return token != 0u && _used.contains(token);
}

uint32_t SpawnTokenAllocator::allocate() noexcept {
    constexpr uint32_t kCoroTerminalToken = 0xFFFFFFFFu;
    while (_next != kCoroTerminalToken && _used.contains(_next)) {
        ++_next;
    }
    LUISA_ASSERT(_next != kCoroTerminalToken,
                 "Coroutine spawn token space is exhausted.");
    auto tok = _next++;
    _used.emplace(tok);
    return tok;
}

DomainSpawnLoweringResult coro_spawn_lower_domain_sites(
    xir::Module *module,
    xir::Function *coro_func,
    luisa::span<const TopRootArgumentSpec> top_root_arguments,
    SpawnTokenAllocator &token_allocator,
    const xir::XIRPassVerificationTransaction *verification_transaction,
    bool verify_intermediate_xir,
    size_t &next_site_global_id) noexcept {

    DomainSpawnLoweringResult result;
    if (module == nullptr || coro_func == nullptr) {
        return result;
    }
    auto *def = coro_func->definition();
    LUISA_ASSERT(def != nullptr && def->body_block() != nullptr,
                 "Invalid coroutine function in spawn lowering.");

    struct PendingChildBuild {
        size_t site_idx{0u};
        size_t job_idx{0u};
        size_t site_desc_idx{0u};
        luisa::vector<CaptureLeafAccess> job_accesses;
        luisa::vector<luisa::vector<ScalarLeafDesc>> capture_leaves;
        luisa::vector<size_t> resource_root_arg_index;
    };
    luisa::vector<SpawnSiteDesc> discovered_sites;
    luisa::vector<PendingChildBuild> pending_children;

    luisa::unordered_map<const xir::Value *, size_t> arg_to_root_idx;
    size_t cur_arg_idx = 0u;
    for (auto *arg : coro_func->arguments()) {
        if (cur_arg_idx < top_root_arguments.size()) {
            arg_to_root_idx.emplace(arg, cur_arg_idx);
        }
        ++cur_arg_idx;
    }

    // Phase A: iteratively discover and lower live `$spawn` CallInsts in `coro_func`.
    for (;;) {
        xir::CallInst *next_call = nullptr;
        xir::Function *site_fn = nullptr;
        for (auto *bb : def->basic_blocks()) {
            for (auto *inst : bb->instructions()) {
                if (!inst->isa<xir::CallInst>()) { continue; }
                auto *c = static_cast<xir::CallInst *>(inst);
                auto *callee = c->callee();
                auto *md = callee != nullptr ? callee->find_metadata<xir::CoroSpawnMD>() : nullptr;
                if (md != nullptr && md->descriptor.role == xir::CoroSpawnRole::SITE) {
                    next_call = c;
                    site_fn = callee;
                    break;
                }
            }
            if (next_call != nullptr) { break; }
        }
        if (next_call == nullptr) { break; }

        const size_t site_desc_idx = discovered_sites.size();
        discovered_sites.emplace_back(inspect_spawn_site_callable(site_fn));
        const auto &site_desc = discovered_sites[site_desc_idx];

        const size_t site_idx = next_site_global_id++;
        auto &site_out = result.sites.emplace_back();
        site_out.site_index = site_idx;
        site_out.spawn_name = site_desc.name;

        const size_t num_caps = site_desc.captures.size();
        const size_t num_jobs = site_desc.jobs.size();
        LUISA_ASSERT(next_call->argument_count() == num_caps,
                     "$spawn site call argument count mismatch.");

        luisa::vector<xir::Value *> parent_ops(num_caps, nullptr);
        luisa::vector<size_t> res_root_arg_idx(num_caps, static_cast<size_t>(-1));
        for (size_t c = 0u; c < num_caps; ++c) {
            parent_ops[c] = next_call->argument(c);
            if (site_desc.captures[c].is_resource) {
                auto it = arg_to_root_idx.find(parent_ops[c]);
                LUISA_ASSERT(it != arg_to_root_idx.end(),
                             "$spawn captured resource '{}' does not trace to a coroutine root argument.",
                             site_desc.captures[c].name);
                res_root_arg_idx[c] = it->second;
            }
        }

        luisa::vector<luisa::vector<ScalarLeafDesc>> capture_leaves(num_caps);
        for (size_t c = 0u; c < num_caps; ++c) {
            if (!site_desc.captures[c].is_resource) {
                capture_leaves[c] = flatten_type_leaves(site_desc.captures[c].type);
            }
        }

        luisa::vector<luisa::vector<CaptureLeafAccess>> job_accesses(num_jobs);
        for (size_t m = 0u; m < num_jobs; ++m) {
            const auto &jr = site_desc.jobs[m];
            analyze_job_capture_accesses(
                jr.job_callable, site_desc.captures, jr.capture_indices,
                capture_leaves, job_accesses[m]);
        }

        auto post_usage = analyze_post_spawn_usage(
            def, next_call, site_desc.captures, parent_ops, capture_leaves);

        luisa::vector<uint8_t> job_is_joined(num_jobs, 0u);
        bool any_joined = false;
        for (size_t m = 0u; m < num_jobs; ++m) {
            bool joined = false;
            for (size_t c = 0u; c < num_caps; ++c) {
                auto &acc = job_accesses[m][c];
                const auto &cap = site_desc.captures[c];
                if (cap.is_resource) {
                    if (acc.write_resource && post_usage.used_resources.contains(parent_ops[c])) {
                        joined = true;
                        break;
                    }
                    if (acc.read_resource && post_usage.written_resources.contains(parent_ops[c])) {
                        joined = true;
                        break;
                    }
                } else if (cap.is_lvalue) {
                    if (auto *alloca = resolve_lvalue_target(parent_ops[c]).alloca) {
                        auto it = post_usage.leaf_used_after.find(alloca);
                        if (it != post_usage.leaf_used_after.end()) {
                            for (size_t li = 0u; li < capture_leaves[c].size(); ++li) {
                                if (acc.write_leaves[li] != 0u && it->second[li] != 0u) {
                                    joined = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (joined) { break; }
            }
            if (!joined) {
                for (size_t c = 0u; c < num_caps; ++c) {
                    if (!site_desc.captures[c].is_resource) { continue; }
                    if (job_accesses[m][c].write_resource) {
                        for (size_t k = 0u; k < num_jobs; ++k) {
                            if (k != m && (job_accesses[k][c].read_resource || job_accesses[k][c].write_resource)) {
                                joined = true;
                                break;
                            }
                        }
                    }
                }
            }
            job_is_joined[m] = joined ? 1u : 0u;
            any_joined |= joined;
        }
        site_out.is_joined = any_joined;

        bool steal_first = any_joined &&
                           num_jobs >= 2u &&
                           job_is_joined[0] != 0u;
        if (steal_first) {
            for (size_t c = 0u; c < num_caps && steal_first; ++c) {
                if (!site_desc.captures[c].is_lvalue) { continue; }
                for (size_t li = 0u; li < capture_leaves[c].size(); ++li) {
                    const bool j0_touches =
                        job_accesses[0][c].read_leaves[li] != 0u ||
                        job_accesses[0][c].write_leaves[li] != 0u;
                    if (!j0_touches) { continue; }
                    for (size_t k = 1u; k < num_jobs; ++k) {
                        if (job_accesses[k][c].write_leaves[li] != 0u) {
                            steal_first = false;
                            break;
                        }
                    }
                    if (!steal_first) { break; }
                }
            }
        }
        site_out.has_stolen_job = steal_first;

        auto *call_bb = next_call->parent_block();
        auto *after_spawn_bb = def->parent_module() ? coro_func->create_basic_block() : nullptr;
        after_spawn_bb->set_name(luisa::format("__luisa_spawn_after_{}", site_idx));
        {
            luisa::vector<xir::Instruction *> tail_insts;
            for (auto *inst = next_call->next(); !inst->is_sentinel(); inst = inst->next()) {
                tail_insts.emplace_back(inst);
            }
            xir::XIRBuilder ab;
            ab.set_insertion_point(after_spawn_bb);
            for (auto *ti : tail_insts) {
                ab.append(ti->remove_self());
            }
        }

        xir::XIRBuilder pre_b;
        pre_b.set_insertion_point(call_bb);

        luisa::vector<xir::Value *> parent_lvalue_ptrs(num_caps, nullptr);
        for (size_t c = 0u; c < num_caps; ++c) {
            const auto &cap = site_desc.captures[c];
            if (cap.is_resource) { continue; }
            if (cap.is_lvalue) {
                parent_lvalue_ptrs[c] = parent_ops[c];
            } else {
                auto *tmp = create_local_alloca(
                    def, cap.type, luisa::format("__spawn_{}_ssa_stage_{}", site_idx, c));
                pre_b.store(tmp, parent_ops[c]);
                parent_lvalue_ptrs[c] = tmp;
            }
        }

        const size_t first_child_idx = steal_first ? 1u : 0u;
        auto *join_counter_alloca = create_dedicated_alloca(
            def, Type::of<uint32_t>(), luisa::format("__spawn_{}_join_counter", site_idx));
        site_out.join_counter_alloca = join_counter_alloca;

        const luisa::string site_label = !site_out.spawn_name.empty() ?
                                             site_out.spawn_name :
                                             luisa::format("spawn{}", site_idx);
        auto make_job_label = [&](size_t raw_idx, luisa::string_view job_name) noexcept -> luisa::string {
            if (!job_name.empty()) {
                return !site_out.spawn_name.empty() ?
                           luisa::format("{}.{}", site_out.spawn_name, job_name) :
                           luisa::string{job_name};
            }
            return luisa::format("{}.job{}", site_label, raw_idx);
        };

        uint32_t init_join_count = steal_first ? 1u : 0u;
        for (size_t jm = first_child_idx; jm < num_jobs; ++jm) {
            const size_t ci = jm - first_child_idx;
            auto &jp = site_out.jobs.emplace_back();
            jp.job_index = ci;
            jp.job_name = site_desc.jobs[jm].name;
            jp.domain_name = make_job_label(jm, jp.job_name);
            jp.is_joined = job_is_joined[jm] != 0u;
            if (jp.is_joined) {
                ++init_join_count;
            }
        }
        pre_b.store(join_counter_alloca, module->create_constant(Type::of<uint32_t>(), &init_join_count));

        struct ParentLeafSlot {
            xir::AllocaInst *in_alloca{nullptr};
            xir::AllocaInst *wb_alloca{nullptr};
            bool needed_as_input{false};
            bool needed_as_writeback{false};
        };
        luisa::vector<luisa::vector<ParentLeafSlot>> parent_leaf_slots(num_caps);
        for (size_t c = 0u; c < num_caps; ++c) {
            parent_leaf_slots[c].resize(capture_leaves[c].size());
        }

        for (size_t jm = first_child_idx; jm < num_jobs; ++jm) {
            const size_t ci = jm - first_child_idx;
            auto &jp = site_out.jobs[ci];
            const auto &jr = site_desc.jobs[jm];

            for (uint32_t cap_idx : jr.capture_indices) {
                const auto &cap = site_desc.captures[cap_idx];
                if (cap.is_resource) { continue; }
                const auto &leaves = capture_leaves[cap_idx];
                const auto &acc = job_accesses[jm][cap_idx];
                for (size_t li = 0u; li < leaves.size(); ++li) {
                    const bool r = acc.read_leaves[li] != 0u;
                    const bool w = acc.write_leaves[li] != 0u;
                    if (!r && !w) { continue; }
                    const auto &leaf = leaves[li];
                    auto &pls = parent_leaf_slots[cap_idx][li];
                    luisa::string logical_name = cap.name;
                    for (uint32_t ch : leaf.access_chain) {
                        logical_name.append(luisa::format(".{}", ch));
                    }

                    bool used_after = false;
                    if (w && jp.is_joined) {
                        used_after = true;
                        if (auto *alloca = resolve_lvalue_target(parent_ops[cap_idx]).alloca) {
                            auto it = post_usage.leaf_used_after.find(alloca);
                            used_after = (it != post_usage.leaf_used_after.end() && it->second[li] != 0u);
                        }
                        if (used_after) {
                            pls.needed_as_writeback = true;
                            if (pls.wb_alloca == nullptr) {
                                pls.wb_alloca = create_dedicated_alloca(
                                    def, leaf.carrier_type,
                                    luisa::format("__spawn_{}_wb_{}_{}", site_idx, cap_idx, li));
                            } else {
                                LUISA_ERROR_WITH_LOCATION(
                                    "Static sibling $job bodies inside the same $spawn site cannot both write back to parent scalar '{}'.",
                                    logical_name);
                            }
                            jp.writeback_bindings.emplace_back(LoweredFieldBinding{
                                .parent_alloca = pls.wb_alloca,
                                .logical_name = logical_name,
                                .logical_type = leaf.logical_type,
                                .carrier_type = leaf.carrier_type,
                                .widened_bool = leaf.widened_bool,
                                .access_chain = leaf.access_chain});
                        }
                    }

                    if (r || used_after) {
                        pls.needed_as_input = true;
                        if (pls.in_alloca == nullptr) {
                            pls.in_alloca = create_dedicated_alloca(
                                def, leaf.carrier_type,
                                luisa::format("__spawn_{}_in_{}_{}", site_idx, cap_idx, li));
                        }
                        LoweredFieldBinding fb{
                            .parent_alloca = pls.in_alloca,
                            .logical_name = logical_name,
                            .logical_type = leaf.logical_type,
                            .carrier_type = leaf.carrier_type,
                            .widened_bool = leaf.widened_bool,
                            .access_chain = leaf.access_chain};
                        if (jp.is_joined && !w) {
                            jp.shared_read_bindings.emplace_back(std::move(fb));
                        } else {
                            jp.seed_bindings.emplace_back(std::move(fb));
                        }
                    }
                }
            }

            pending_children.emplace_back(PendingChildBuild{
                .site_idx = result.sites.size() - 1u,
                .job_idx = ci,
                .site_desc_idx = site_desc_idx,
                .job_accesses = job_accesses[jm],
                .capture_leaves = capture_leaves,
                .resource_root_arg_index = res_root_arg_idx});
        }

        for (size_t c = 0u; c < num_caps; ++c) {
            if (site_desc.captures[c].is_resource) { continue; }
            for (size_t li = 0u; li < capture_leaves[c].size(); ++li) {
                auto &pls = parent_leaf_slots[c][li];
                if (!pls.needed_as_input && !pls.needed_as_writeback) { continue; }
                const auto &leaf = capture_leaves[c][li];
                auto *ptr = make_leaf_pointer(module, pre_b, parent_lvalue_ptrs[c], leaf);
                auto *val = pre_b.load(leaf.logical_type, ptr);
                auto *carrier = encode_leaf_to_carrier(module, pre_b, val, leaf.widened_bool);
                if (pls.needed_as_input) {
                    pre_b.store(pls.in_alloca, carrier);
                }
                if (pls.needed_as_writeback) {
                    pre_b.store(pls.wb_alloca, carrier);
                }
            }
        }

        auto make_parent_bridge_slots = [&]() {
            luisa::vector<xir::CoroSuspendBridgeAccess> accesses;
            luisa::vector<xir::Value *> values;
            auto append = [&](xir::Value *val, xir::CoroSuspendBridgeAccess acc) {
                accesses.emplace_back(acc);
                values.emplace_back(val);
            };
            append(join_counter_alloca, xir::CoroSuspendBridgeAccess::READ_WRITE);
            for (size_t c = 0u; c < num_caps; ++c) {
                for (size_t li = 0u; li < parent_leaf_slots[c].size(); ++li) {
                    auto &pls = parent_leaf_slots[c][li];
                    if (pls.in_alloca != nullptr) {
                        append(pls.in_alloca, xir::CoroSuspendBridgeAccess::READ_WRITE);
                    }
                    if (pls.wb_alloca != nullptr) {
                        append(pls.wb_alloca, xir::CoroSuspendBridgeAccess::READ_WRITE);
                    }
                }
            }
            return std::pair{std::move(accesses), std::move(values)};
        };

        auto emit_unpack_writebacks = [&](xir::XIRBuilder &ub) noexcept {
            for (size_t c = 0u; c < num_caps; ++c) {
                if (site_desc.captures[c].is_resource) { continue; }
                for (size_t li = 0u; li < parent_leaf_slots[c].size(); ++li) {
                    auto &pls = parent_leaf_slots[c][li];
                    if (!pls.needed_as_writeback) { continue; }
                    const auto &leaf = capture_leaves[c][li];
                    auto *carrier = ub.load(leaf.carrier_type, pls.wb_alloca);
                    auto *val = decode_carrier_to_leaf(module, ub, carrier, leaf.widened_bool);
                    auto *ptr = make_leaf_pointer(module, ub, parent_lvalue_ptrs[c], leaf);
                    ub.store(ptr, val);
                }
            }
        };

        const uint32_t admit_token = token_allocator.allocate();
        site_out.spawn_token = admit_token;
        site_out.admit_suspend_name =
            steal_first ?
                make_job_label(0u, site_desc.jobs[0].name) :
                (site_out.is_joined ? luisa::format("{}.join", site_label) :
                                      luisa::format("{}.after", site_label));

        auto *admit_suspend_bb = coro_func->create_basic_block();
        admit_suspend_bb->set_name(luisa::format("__luisa_spawn_admit_susp_{}", site_idx));
        auto *admit_resume_bb = coro_func->create_basic_block();
        admit_resume_bb->set_name(luisa::format("__luisa_spawn_admit_res_{}", site_idx));

        pre_b.cond_br(module->create_constant_one(Type::of<bool>()), admit_suspend_bb, admit_resume_bb);

        {
            xir::XIRBuilder sb;
            sb.set_insertion_point(admit_suspend_bb);
            auto [bacc, bvals] = make_parent_bridge_slots();
            sb.coro_suspend(admit_token, site_out.admit_suspend_name, nullptr,
                            {}, {}, {}, {}, bacc, bvals);
        }

        xir::XIRBuilder rb;
        rb.set_insertion_point(admit_resume_bb);
        rb.coro_resume(admit_token, nullptr);

        if (!steal_first) {
            site_out.join_token = admit_token;
            emit_unpack_writebacks(rb);
            rb.br(after_spawn_bb);
        } else {
            const uint32_t join_token = token_allocator.allocate();
            site_out.join_token = join_token;
            site_out.join_suspend_name = luisa::format("{}.join", site_label);

            auto *stolen_done_bb = coro_func->create_basic_block();
            stolen_done_bb->set_name(luisa::format("__luisa_spawn_stolen_done_{}", site_idx));
            auto *join_suspend_bb = coro_func->create_basic_block();
            join_suspend_bb->set_name(luisa::format("__luisa_spawn_join_susp_{}", site_idx));
            auto *join_resume_bb = coro_func->create_basic_block();
            join_resume_bb->set_name(luisa::format("__luisa_spawn_join_res_{}", site_idx));

            const auto &stolen_rec = site_desc.jobs[0];
            luisa::vector<xir::Value *> stolen_arg_repl;
            stolen_arg_repl.reserve(stolen_rec.capture_indices.size());
            for (uint32_t cap_idx : stolen_rec.capture_indices) {
                stolen_arg_repl.emplace_back(parent_ops[cap_idx]);
            }
            XIRModuleCloneContext clone_ctx{
                .src_module = module,
                .dst_module = module,
                .token_allocator = &token_allocator,
                .remap_cloned_coro_tokens = true};
            LocalCloneResolver lres;
            lres.ctx = &clone_ctx;
            clone_block_instructions_with_remap(
                clone_ctx, lres, def, stolen_rec.job_callable->definition(),
                admit_resume_bb, stolen_done_bb, stolen_arg_repl, true);

            {
                xir::XIRBuilder jb;
                jb.set_insertion_point(stolen_done_bb);
                jb.cond_br(module->create_constant_one(Type::of<bool>()),
                           join_suspend_bb, join_resume_bb);
            }
            {
                xir::XIRBuilder jsb;
                jsb.set_insertion_point(join_suspend_bb);
                auto [bacc, bvals] = make_parent_bridge_slots();
                jsb.coro_suspend(join_token, site_out.join_suspend_name, nullptr,
                                 {}, {}, {}, {}, bacc, bvals);
            }
            {
                xir::XIRBuilder jrb;
                jrb.set_insertion_point(join_resume_bb);
                jrb.coro_resume(join_token, nullptr);
                emit_unpack_writebacks(jrb);
                jrb.br(after_spawn_bb);
            }
        }

        next_call->set_operands({});
        next_call->remove_self();

        if (steal_first) {
            auto sub_call_info = xir::coro_call_pass_run_on_function(coro_func);
            result.extra_coro_call_count += sub_call_info.callable_count;
            auto destr_info = xir::destructure_cfg_pass_run_on_function(
                coro_func,
                {.verification_transaction =
                     verify_intermediate_xir ? nullptr : verification_transaction});
            result.nested_pass_boundary_verifier_count += destr_info.boundary_verifier_count;
            LUISA_ASSERT(destr_info.succeeded(),
                         "Destructuring stolen $spawn job inside coroutine failed.");
            token_allocator.reserve_existing_tokens(coro_func);
        }
    }

    token_allocator.reserve_existing_tokens(coro_func);

    // Phase B: synthesize an independent `xir::Module` + `child_root` for each non-stolen child job.
    for (auto &pb : pending_children) {
        auto &site_out = result.sites[pb.site_idx];
        auto &jp = site_out.jobs[pb.job_idx];
        const auto &site_rec = discovered_sites[pb.site_desc_idx];
        const size_t raw_job_idx = (site_out.has_stolen_job ? 1u : 0u) + pb.job_idx;
        const auto &job_rec = site_rec.jobs[raw_job_idx];
        auto *src_job_fn = job_rec.job_callable;
        LUISA_ASSERT(src_job_fn != nullptr && src_job_fn->definition() != nullptr,
                     "Spawn job callable has no definition.");

        auto child_mod = luisa::make_unique<xir::Module>();
        auto *child_root = child_mod->create_callable(nullptr);
        child_root->set_name(luisa::format("__luisa_spawn_child_root_s{}_j{}",
                                           site_out.site_index, pb.job_idx));

        luisa::vector<xir::Argument *> child_root_args;
        child_root_args.reserve(top_root_arguments.size());
        for (const auto &spec : top_root_arguments) {
            auto *na = spec.type->is_resource() ?
                           static_cast<xir::Argument *>(child_root->create_resource_argument(spec.type)) :
                           child_root->create_argument(spec.type, spec.is_reference);
            if (!spec.name.empty()) { na->set_name(spec.name); }
            child_root_args.emplace_back(na);
        }

        auto *child_def = child_root->definition();
        auto *entry_bb = child_def->create_body_block();
        auto *susp_bb = child_root->create_basic_block();
        auto *res_bb = child_root->create_basic_block();
        auto *exit_bb = jp.is_joined ? child_root->create_basic_block() : nullptr;

        entry_bb->set_name("__child_prologue");
        susp_bb->set_name("__child_entry_susp");
        res_bb->set_name("__child_entry_res");
        if (exit_bb != nullptr) { exit_bb->set_name("__child_join_exit"); }

        luisa::vector<xir::CoroSuspendBridgeAccess> entry_acc;
        luisa::vector<xir::Value *> entry_vals;
        auto add_entry_bridge = [&](xir::AllocaInst *a,
                                    xir::CoroSuspendBridgeAccess acc = xir::CoroSuspendBridgeAccess::WRITE) {
            entry_acc.emplace_back(acc);
            entry_vals.emplace_back(a);
        };

        xir::AllocaInst *parent_slot_alloca = nullptr;
        if (jp.is_joined) {
            parent_slot_alloca = create_dedicated_alloca(
                child_def, Type::of<uint32_t>(), "__child_parent_slot");
            jp.parent_slot_alloca = parent_slot_alloca;
            add_entry_bridge(parent_slot_alloca);
        }

        // Map (cap_idx, leaf_idx) via logical_name -> child bridge alloca for input/writeback unpacking.
        luisa::unordered_map<luisa::string, xir::AllocaInst *> child_in_allocas_by_logical;
        for (size_t bi = 0u; bi < jp.shared_read_bindings.size(); ++bi) {
            auto &fb = jp.shared_read_bindings[bi];
            auto *a = create_dedicated_alloca(
                child_def, fb.carrier_type, luisa::format("__child_sr_{}", bi), true);
            fb.child_alloca = a;
            child_in_allocas_by_logical.emplace(fb.logical_name, a);
            add_entry_bridge(a);
        }
        for (size_t bi = 0u; bi < jp.seed_bindings.size(); ++bi) {
            auto &fb = jp.seed_bindings[bi];
            auto *a = create_dedicated_alloca(
                child_def, fb.carrier_type, luisa::format("__child_seed_{}", bi), false);
            fb.child_alloca = a;
            child_in_allocas_by_logical.emplace(fb.logical_name, a);
            add_entry_bridge(a);
        }
        for (size_t bi = 0u; bi < jp.writeback_bindings.size(); ++bi) {
            auto &fb = jp.writeback_bindings[bi];
            auto *a = create_dedicated_alloca(
                child_def, fb.carrier_type, luisa::format("__child_wb_{}", bi), false);
            fb.child_alloca = a;
        }

        luisa::unordered_map<size_t, xir::AllocaInst *> cap_local_aggs;
        for (uint32_t cap_idx : job_rec.capture_indices) {
            const auto &cap = site_rec.captures[cap_idx];
            if (cap.is_resource || cap_local_aggs.contains(cap_idx)) { continue; }
            auto *agg = create_local_alloca(child_def, cap.type, cap.name);
            cap_local_aggs.emplace(cap_idx, agg);
        }

        jp.child_entry_token = token_allocator.allocate();
        jp.child_entry_suspend_name = jp.domain_name;

        {
            xir::XIRBuilder eb;
            eb.set_insertion_point(entry_bb);
            eb.cond_br(child_mod->create_constant_one(Type::of<bool>()), susp_bb, res_bb);

            xir::XIRBuilder sb;
            sb.set_insertion_point(susp_bb);
            sb.coro_suspend(jp.child_entry_token, jp.child_entry_suspend_name, nullptr,
                            {}, {}, {}, {}, entry_acc, entry_vals);
        }

        xir::XIRBuilder rb;
        rb.set_insertion_point(res_bb);
        rb.coro_resume(jp.child_entry_token, nullptr);

        for (auto &[cidx, agg] : cap_local_aggs) {
            const auto &cap = site_rec.captures[cidx];
            const auto &leaves = pb.capture_leaves[cidx];
            for (size_t li = 0u; li < leaves.size(); ++li) {
                const auto &leaf = leaves[li];
                luisa::string logical_name = cap.name;
                for (uint32_t ch : leaf.access_chain) {
                    logical_name.append(luisa::format(".{}", ch));
                }
                auto it = child_in_allocas_by_logical.find(logical_name);
                if (it == child_in_allocas_by_logical.end()) { continue; }
                auto *carrier = rb.load(leaf.carrier_type, it->second);
                auto *val = decode_carrier_to_leaf(child_mod.get(), rb, carrier, leaf.widened_bool);
                auto *ptr = make_leaf_pointer(child_mod.get(), rb, agg, leaf);
                rb.store(ptr, val);
            }
        }

        luisa::vector<xir::Value *> child_job_args;
        luisa::unordered_map<size_t, xir::Value *> child_ssa_val_args;
        for (uint32_t cap_idx : job_rec.capture_indices) {
            const auto &cap = site_rec.captures[cap_idx];
            if (cap.is_resource) {
                child_job_args.emplace_back(child_root_args[pb.resource_root_arg_index[cap_idx]]);
            } else if (cap.is_lvalue) {
                child_job_args.emplace_back(cap_local_aggs.at(cap_idx));
            } else {
                auto [it, ins] = child_ssa_val_args.try_emplace(cap_idx, nullptr);
                if (ins) {
                    it->second = rb.load(cap.type, cap_local_aggs.at(cap_idx));
                }
                child_job_args.emplace_back(it->second);
            }
        }

        XIRModuleCloneContext child_clone_ctx{
            .src_module = module,
            .dst_module = child_mod.get(),
            .token_allocator = &token_allocator,
            .remap_cloned_coro_tokens = true};
        LocalCloneResolver child_res;
        child_res.ctx = &child_clone_ctx;
        clone_block_instructions_with_remap(
            child_clone_ctx, child_res, child_def, src_job_fn->definition(),
            res_bb, exit_bb, child_job_args, true);

        if (jp.is_joined) {
            jp.child_exit_token = token_allocator.allocate();
            jp.child_join_suspend_name = luisa::format("{}.join_exit", jp.domain_name);

            auto *exit_susp_bb = child_root->create_basic_block();
            auto *exit_res_bb = child_root->create_basic_block();
            exit_susp_bb->set_name("__child_join_susp");
            exit_res_bb->set_name("__child_join_res");

            xir::XIRBuilder eb;
            eb.set_insertion_point(exit_bb);
            luisa::unordered_map<luisa::string, std::pair<size_t, size_t>> wb_coords;
            for (size_t c = 0u; c < site_rec.captures.size(); ++c) {
                const auto &cap = site_rec.captures[c];
                for (size_t li = 0u; li < pb.capture_leaves[c].size(); ++li) {
                    luisa::string logical_name = cap.name;
                    for (uint32_t ch : pb.capture_leaves[c][li].access_chain) {
                        logical_name.append(luisa::format(".{}", ch));
                    }
                    wb_coords.emplace(std::move(logical_name), std::pair{c, li});
                }
            }
            for (auto &fb : jp.writeback_bindings) {
                auto [cidx, li] = wb_coords.at(fb.logical_name);
                const auto &leaf = pb.capture_leaves[cidx][li];
                auto *ptr = make_leaf_pointer(child_mod.get(), eb, cap_local_aggs.at(cidx), leaf);
                auto *val = eb.load(leaf.logical_type, ptr);
                auto *carrier = encode_leaf_to_carrier(child_mod.get(), eb, val, leaf.widened_bool);
                eb.store(fb.child_alloca, carrier);
            }
            eb.cond_br(child_mod->create_constant_one(Type::of<bool>()), exit_susp_bb, exit_res_bb);

            luisa::vector<xir::CoroSuspendBridgeAccess> join_acc;
            luisa::vector<xir::Value *> join_vals;
            auto add_join_bridge = [&](xir::AllocaInst *a) {
                join_acc.emplace_back(xir::CoroSuspendBridgeAccess::READ_WRITE);
                join_vals.emplace_back(a);
            };
            add_join_bridge(parent_slot_alloca);
            for (auto &fb : jp.writeback_bindings) {
                add_join_bridge(fb.child_alloca);
            }
            {
                xir::XIRBuilder jsb;
                jsb.set_insertion_point(exit_susp_bb);
                jsb.coro_suspend(jp.child_exit_token, jp.child_join_suspend_name, nullptr,
                                 {}, {}, {}, {}, join_acc, join_vals);
            }
            {
                xir::XIRBuilder jrb;
                jrb.set_insertion_point(exit_res_bb);
                jrb.coro_resume(jp.child_exit_token, nullptr);
                jrb.return_void();
            }
        }

        if (exit_bb != nullptr && exit_bb->use_list().empty() && !exit_bb->is_terminated()) {
            xir::XIRBuilder db;
            db.set_insertion_point(exit_bb);
            db.unreachable_();
        }

        jp.child_module = std::move(child_mod);
        jp.child_root = child_root;
    }

    erase_spawn_helpers_and_dead_callables(module, coro_func);
    return result;
}

void coro_spawn_ensure_unique_domain_tokens(
    xir::Function *coro_func,
    SpawnTokenAllocator &token_allocator,
    luisa::unordered_set<uint32_t> &reserved_elsewhere) noexcept {
    if (coro_func == nullptr || coro_func->definition() == nullptr) { return; }
    auto *def = coro_func->definition();
    luisa::unordered_map<uint32_t, uint32_t> remapped;
    luisa::vector<xir::CoroSuspendInst *> suspends;
    luisa::vector<xir::CoroResumeInst *> resumes;
    for (auto *bb : def->basic_blocks()) {
        for (auto *inst : bb->instructions()) {
            if (inst->isa<xir::CoroSuspendInst>()) {
                auto *sp = static_cast<xir::CoroSuspendInst *>(inst);
                if (reserved_elsewhere.contains(sp->token())) {
                    suspends.emplace_back(sp);
                } else {
                    token_allocator.reserve(sp->token());
                    reserved_elsewhere.emplace(sp->token());
                }
            } else if (inst->isa<xir::CoroResumeInst>()) {
                auto *rs = static_cast<xir::CoroResumeInst *>(inst);
                if (reserved_elsewhere.contains(rs->token())) {
                    resumes.emplace_back(rs);
                }
            }
        }
    }
    for (auto *sp : suspends) {
        auto old_tok = sp->token();
        auto [it, ins] = remapped.try_emplace(old_tok, 0u);
        if (ins) {
            it->second = token_allocator.allocate();
            reserved_elsewhere.emplace(it->second);
        }
        static_cast<void>(clone_suspend_with_token(sp, it->second));
    }
    for (auto *rs : resumes) {
        if (auto it = remapped.find(rs->token()); it != remapped.end()) {
            static_cast<void>(clone_resume_with_token(rs, it->second));
        }
    }
}

}// namespace luisa::compute::detail
