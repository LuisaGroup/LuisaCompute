#include "coro_spawn_internal.h"

#include <algorithm>
#include <utility>

#include <luisa/ast/coro_suspend.h>
#include <luisa/core/logging.h>
#include <luisa/core/stl/format.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/passes/coro_call.h>
#include <luisa/xir/passes/coro_rematerialize.h>
#include <luisa/xir/passes/destructure_cfg.h>

namespace luisa::compute::detail {

static void build_child_domain(
    xir::Module *module,
    const SpawnSiteDesc &site_rec,
    const SpawnJobDesc &job_rec,
    size_t site_index,
    LoweredJobPlan &jp,
    xir::BasicBlock *continuation,
    luisa::span<const TopRootArgumentSpec> top_root_arguments,
    luisa::span<xir::Argument *const> source_arguments,
    luisa::span<const luisa::vector<ScalarLeafDesc>> capture_leaves,
    xir::CoroTokenAllocator &token_allocator) noexcept {
    auto child_mod = luisa::make_unique<xir::Module>();
    auto *child_root = child_mod->create_callable(nullptr);
    child_root->set_name(luisa::format("__luisa_spawn_child_root_s{}_j{}",
                                       site_index, jp.job_index));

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
    auto *exit_bb = child_root->create_basic_block();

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

    auto *parent_slot_alloca = create_dedicated_alloca(
        child_def, Type::of<uint32_t>(), "__child_parent_slot");
    jp.parent_slot_alloca = parent_slot_alloca;
    add_entry_bridge(parent_slot_alloca);

    for (size_t bi = 0u; bi < jp.shared_read_bindings.size(); ++bi) {
        auto &fb = jp.shared_read_bindings[bi];
        auto *a = create_dedicated_alloca(
            child_def, fb.carrier_type, luisa::format("__child_sr_{}", bi), true);
        fb.child_alloca = a;
        add_entry_bridge(a);
    }
    for (size_t bi = 0u; bi < jp.seed_bindings.size(); ++bi) {
        auto &fb = jp.seed_bindings[bi];
        auto *a = create_dedicated_alloca(
            child_def, fb.carrier_type, luisa::format("__child_seed_{}", bi), false);
        fb.child_alloca = a;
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
        if (cap.is_resource || cap.replayable || cap_local_aggs.contains(cap_idx)) { continue; }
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

    // Use typed coordinates in the capture layout. Debug names play no
    // part in reconstructing or writing back a task's state.
    auto unpack = [&](const LoweredFieldBinding &binding) noexcept {
        const auto &leaf = capture_leaves[binding.capture_index][binding.leaf_index];
        auto *parent = cap_local_aggs.at(binding.capture_index);
        auto *carrier = rb.load(leaf.carrier_type, binding.child_alloca);
        auto *value = decode_carrier_to_leaf(child_mod.get(), rb, carrier, leaf.widened_bool);
        rb.store(make_leaf_pointer(child_mod.get(), rb, parent, leaf), value);
    };
    for (auto &binding : jp.shared_read_bindings) { unpack(binding); }
    for (auto &binding : jp.seed_bindings) { unpack(binding); }

    XIRModuleCloneContext child_clone_ctx{
        .src_module = module,
        .dst_module = child_mod.get(),
        .token_allocator = &token_allocator};
    LocalCloneResolver child_res;
    child_res.ctx = &child_clone_ctx;
    for (size_t i = 0u; i < source_arguments.size(); ++i) {
        child_res.value_map.emplace(source_arguments[i], child_root_args[i]);
    }
    // Clone the approved pure DAG at the resumed child entry. Sharing the
    // resolver memoizes common operands and keeps dispatch arguments bound.
    auto replay = [&](auto &&self, xir::Value *v) noexcept -> void {
        if (!v || child_res.value_map.contains(v) || !v->isa<xir::Instruction>()) { return; }
        auto *inst = static_cast<xir::Instruction *>(v);
        for (auto *operand : inst->operand_uses()) { self(self, operand->value()); }
        child_res.value_map.emplace(inst, inst->clone_with_metadata(rb, child_res));
    };
    for (auto idx : job_rec.capture_indices) {
        const auto &cap = site_rec.captures[idx];
        xir::Value *value = nullptr;
        if (cap.is_resource) {
            LUISA_ASSERT(child_res.value_map.contains(cap.value),
                         "$await resource does not trace to a dispatch argument.");
            continue;
        } else if (cap.replayable) {
            replay(replay, cap.value);
            continue;
        } else if (cap.is_lvalue) {
            value = cap_local_aggs.at(idx);
        } else {
            value = rb.load(cap.type, cap_local_aggs.at(idx));
        }
        child_res.value_map.emplace(cap.value, value);
    }
    clone_task_region(child_clone_ctx, child_res, child_def, job_rec,
                      continuation, res_bb, exit_bb);

    jp.child_exit_token = token_allocator.allocate();
    jp.child_join_suspend_name = luisa::format("{}.join_exit", jp.domain_name);

    auto *exit_susp_bb = child_root->create_basic_block();
    auto *exit_res_bb = child_root->create_basic_block();
    exit_susp_bb->set_name("__child_join_susp");
    exit_res_bb->set_name("__child_join_res");

    xir::XIRBuilder eb;
    eb.set_insertion_point(exit_bb);
    for (auto &fb : jp.writeback_bindings) {
        const auto &leaf = capture_leaves[fb.capture_index][fb.leaf_index];
        auto *local = cap_local_aggs.at(fb.capture_index);
        auto *ptr = make_leaf_pointer(child_mod.get(), eb, local, leaf);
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

    jp.child_module = std::move(child_mod);
    jp.child_root = child_root;
}

DomainSpawnLoweringResult coro_spawn_lower_domain_sites(
    xir::Module *module,
    xir::Function *coro_func,
    luisa::span<const TopRootArgumentSpec> top_root_arguments,
    xir::CoroTokenAllocator &token_allocator,
    const xir::XIRPassVerificationTransaction *verification_transaction,
    bool verify_intermediate_xir,
    bool fuse_tasks, size_t &next_site_global_id) noexcept {

    DomainSpawnLoweringResult result;
    if (module == nullptr || coro_func == nullptr) {
        return result;
    }
    auto *def = coro_func->definition();
    LUISA_ASSERT(def != nullptr && def->body_block() != nullptr,
                 "Invalid coroutine function in spawn lowering.");

    luisa::vector<xir::Argument *> source_arguments;
    for (auto *arg : coro_func->arguments()) {
        source_arguments.emplace_back(arg);
    }
    LUISA_ASSERT(source_arguments.size() == top_root_arguments.size(),
                 "Dispatch signature mismatch before task extraction.");

    // The initial callable pass excludes task regions. Whenever a region
    // becomes part of this domain, lower its suspending calls before
    // looking for another group, including calls with nested awaits.
    auto lower_adopted_tasks = [&] {
        auto sub_call_info = xir::coro_call_pass_run_on_function(coro_func, token_allocator);
        result.extra_coro_call_count += sub_call_info.callable_count;
        auto destr_info = xir::destructure_cfg_pass_run_on_function(
            coro_func,
            {.verification_transaction =
                 verify_intermediate_xir ? nullptr : verification_transaction});
        result.nested_pass_boundary_verifier_count += destr_info.boundary_verifier_count;
        LUISA_ASSERT(destr_info.succeeded(),
                     "Destructuring adopted $async task inside coroutine failed.");
    };

    // A parked parent cannot enter any other group until this one has
    // joined. Reuse its input slots by carrier type across parked sites
    // in the same domain. A stolen continuation can launch nested work
    // while its children still read those inputs, so it stays private.
    luisa::unordered_map<const Type *, luisa::vector<xir::AllocaInst *>> parked_inputs;
    bool adopted = false;
    for (;;) {
        auto site_desc = find_spawn_site(def);
        auto *spawn = site_desc.group;
        if (!spawn) { break; }
        auto *after_spawn_bb = spawn->merge_block();

        const size_t num_caps = site_desc.captures.size();
        const size_t num_jobs = site_desc.jobs.size();
        luisa::vector<xir::Value *> parent_ops(num_caps, nullptr);
        for (size_t c = 0u; c < num_caps; ++c) {
            parent_ops[c] = site_desc.captures[c].value;
        }
        const auto replay = xir::coro_replayable_inputs(parent_ops);

        luisa::vector<luisa::vector<ScalarLeafDesc>> capture_leaves(num_caps);
        for (size_t c = 0u; c < num_caps; ++c) {
            auto &cap = site_desc.captures[c];
            cap.replayable = replay[c] != 0u;
            if (!cap.is_resource && !cap.replayable) {
                capture_leaves[c] = flatten_type_leaves(site_desc.captures[c].type);
            }
        }

        luisa::vector<luisa::vector<CaptureLeafAccess>> job_accesses(num_jobs);
        for (size_t m = 0u; m < num_jobs; ++m) {
            const auto &jr = site_desc.jobs[m];
            analyze_job_capture_accesses(
                jr, site_desc.captures,
                capture_leaves, job_accesses[m]);
        }

        // A final child has no sibling to overlap. Price the fields that
        // actually survive to its entry, including private read-modify-write
        // state, before deciding whether to allocate its own domain.
        if (num_jobs == 1u) {
            plan_task_transfers(def, site_desc, 0u, capture_leaves, job_accesses);
        }
        // Recollect regions after coalescing: formerly shared temporaries
        // may now be local to one component. Do not allocate a site ID yet.
        if (coalesce_tasks(site_desc, capture_leaves, job_accesses, fuse_tasks)) {
            lower_adopted_tasks();
            adopted = true;
            continue;
        }
        // Conflicting tasks are already a single ordered component. Move
        // only its descriptor, never instructions or the group's CFG edges.
        for (size_t i = 1u; i < num_jobs; ++i) {
            if (!spawn->task_is_inline(i)) { continue; }
            auto keep_in_parent = [i](auto &items) noexcept {
                std::rotate(items.begin(), items.begin() + i, items.begin() + i + 1u);
            };
            keep_in_parent(site_desc.jobs);
            keep_in_parent(job_accesses);
            break;
        }
        const size_t site_idx = next_site_global_id++;
        auto &site_out = result.sites.emplace_back();
        site_out.site_index = site_idx;
        // Every launched task arrives at this parent lane's join. Post-group
        // liveness only prunes unused scalar writebacks. In particular, two
        // different XIR resources may be overlapping views of the same buffer.
        // No other component writes a scalar observed by the first task.
        const bool steal_first = num_jobs >= 2u;
        site_out.has_stolen_job = steal_first;
        luisa::unordered_map<const Type *, size_t> input_counts;
        auto input_slot = [&](const Type *carrier, size_t capture, size_t leaf) {
            auto allocate = [&] {
                return create_dedicated_alloca(
                    def, carrier, luisa::format("__spawn_{}_in_{}_{}", site_idx, capture, leaf));
            };
            if (steal_first) { return allocate(); }
            auto &pool = parked_inputs[carrier];
            auto pos = input_counts[carrier]++;
            if (pos == pool.size()) { pool.emplace_back(allocate()); }
            return pool[pos];
        };

        xir::XIRBuilder pre_b;
        pre_b.set_insertion_point(spawn->prev());

        luisa::vector<xir::Value *> parent_lvalue_ptrs(num_caps, nullptr);
        for (size_t c = 0u; c < num_caps; ++c) {
            const auto &cap = site_desc.captures[c];
            if (cap.is_resource || cap.replayable) { continue; }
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
        if (num_jobs != 1u) {
            plan_task_transfers(def, site_desc, first_child_idx, capture_leaves, job_accesses);
        }
        const luisa::string site_label = luisa::format("spawn{}", site_idx);
        auto make_job_label = [&](size_t raw_idx, luisa::string_view job_name) noexcept -> luisa::string {
            if (!job_name.empty()) {
                return luisa::string{job_name};
            }
            return luisa::format("{}.job{}", site_label, raw_idx);
        };

        for (size_t jm = first_child_idx; jm < num_jobs; ++jm) {
            const size_t ci = jm - first_child_idx;
            auto &jp = site_out.jobs.emplace_back();
            jp.job_index = ci;
            jp.job_name = site_desc.jobs[jm].name;
            jp.domain_name = make_job_label(jm, jp.job_name);
        }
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

                    if (w && acc.publish[li]) {
                        pls.needed_as_writeback = true;
                        LUISA_ASSERT(pls.wb_alloca == nullptr,
                                     "Uncoalesced shared task result '{}'.", logical_name);
                        pls.wb_alloca = create_dedicated_alloca(
                            def, leaf.carrier_type,
                            luisa::format("__spawn_{}_wb_{}_{}", site_idx, cap_idx, li));
                        jp.writeback_bindings.emplace_back(LoweredFieldBinding{
                            .capture_index = cap_idx,
                            .leaf_index = li,
                            .parent_alloca = pls.wb_alloca,
                            .logical_name = logical_name,
                            .logical_type = leaf.logical_type,
                            .carrier_type = leaf.carrier_type,
                            .widened_bool = leaf.widened_bool,
                            .access_chain = leaf.access_chain});
                    }

                    if (acc.needs_input(li)) {
                        pls.needed_as_input = true;
                        if (pls.in_alloca == nullptr) {
                            pls.in_alloca = input_slot(leaf.carrier_type, cap_idx, li);
                        }
                        LoweredFieldBinding fb{
                            .capture_index = cap_idx,
                            .leaf_index = li,
                            .parent_alloca = pls.in_alloca,
                            .logical_name = logical_name,
                            .logical_type = leaf.logical_type,
                            .carrier_type = leaf.carrier_type,
                            .widened_bool = leaf.widened_bool,
                            .access_chain = leaf.access_chain};
                        // With the parent parked, the input carrier is immutable
                        // until join. Unpacking gives the child a private local,
                        // so a mutation with no live output needs no seed copy.
                        if (!w || (!steal_first && !acc.publish[li])) {
                            jp.shared_read_bindings.emplace_back(std::move(fb));
                        } else {
                            jp.seed_bindings.emplace_back(std::move(fb));
                        }
                    }
                }
            }
        }

        for (size_t c = 0u; c < num_caps; ++c) {
            if (site_desc.captures[c].is_resource) { continue; }
            for (size_t li = 0u; li < capture_leaves[c].size(); ++li) {
                auto &pls = parent_leaf_slots[c][li];
                if (!pls.needed_as_input) { continue; }
                const auto &leaf = capture_leaves[c][li];
                auto *ptr = make_leaf_pointer(module, pre_b, parent_lvalue_ptrs[c], leaf);
                auto *val = pre_b.load(leaf.logical_type, ptr);
                auto *carrier = encode_leaf_to_carrier(module, pre_b, val, leaf.widened_bool);
                pre_b.store(pls.in_alloca, carrier);
            }
        }

        // Admission publishes each input once. Children initialize writable
        // captures from their seeds and always publish their final values,
        // including the original seed when a conditional write was skipped.
        // A stolen task must not replay either snapshot at its join.
        auto make_parent_bridge_slots = [&](bool admit, bool join) {
            luisa::vector<xir::CoroSuspendBridgeAccess> accesses;
            luisa::vector<xir::Value *> values;
            auto append = [&](xir::Value *val, xir::CoroSuspendBridgeAccess acc) {
                accesses.emplace_back(acc);
                values.emplace_back(val);
            };
            for (size_t c = 0u; c < num_caps; ++c) {
                for (size_t li = 0u; li < parent_leaf_slots[c].size(); ++li) {
                    auto &pls = parent_leaf_slots[c][li];
                    if (admit && pls.in_alloca != nullptr) {
                        append(pls.in_alloca, xir::CoroSuspendBridgeAccess::READ);
                    }
                    if (join && pls.wb_alloca != nullptr) {
                        append(pls.wb_alloca, xir::CoroSuspendBridgeAccess::WRITE);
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
                luisa::format("{}.join", site_label);

        auto *admit_suspend_bb = coro_func->create_basic_block();
        admit_suspend_bb->set_name(luisa::format("__luisa_spawn_admit_susp_{}", site_idx));
        auto *admit_resume_bb = coro_func->create_basic_block();
        admit_resume_bb->set_name(luisa::format("__luisa_spawn_admit_res_{}", site_idx));

        pre_b.cond_br(module->create_constant_one(Type::of<bool>()), admit_suspend_bb, admit_resume_bb);

        {
            xir::XIRBuilder sb;
            sb.set_insertion_point(admit_suspend_bb);
            auto [bacc, bvals] = make_parent_bridge_slots(true, !steal_first);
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

            // The first task can stay in place. Only its arrivals are
            // redirected. Nested joins still refer to their own group.
            const auto &first = site_desc.jobs.front();
            // Immutable inputs already have one authoritative parent slot
            // while children borrow it. Reload those same slots on the
            // parent continuation instead of spilling the original again
            // across admission. Keep child-only inputs out of parent I/O.
            for (auto c : first.capture_indices) {
                const auto &cap = site_desc.captures[c];
                if (!cap.is_lvalue || !cap.value->isa<xir::AllocaInst>()) { continue; }
                const auto &mask = job_accesses.front()[c];
                for (size_t li = 0; li < parent_leaf_slots[c].size(); ++li) {
                    auto *slot = parent_leaf_slots[c][li].in_alloca;
                    if (!slot || !mask.read_leaves[li] || mask.write_leaves[li]) { continue; }
                    const auto &leaf = capture_leaves[c][li];
                    auto *carrier = rb.load(leaf.carrier_type, slot);
                    auto *value = decode_carrier_to_leaf(module, rb, carrier, leaf.widened_bool);
                    auto *ptr = make_leaf_pointer(module, rb, parent_lvalue_ptrs[c], leaf);
                    rb.store(ptr, value);
                }
            }
            rb.br(first.entry);
            for (auto *bb : first.blocks) {
                auto *term = bb->terminator();
                if (term->isa<xir::JoinInst>() &&
                    static_cast<xir::JoinInst *>(term)->target_block() == after_spawn_bb) {
                    xir::XIRBuilder done;
                    done.set_insertion_point(term->prev());
                    done.br(stolen_done_bb);
                    term->remove_self();
                }
            }

            {
                xir::XIRBuilder jb;
                jb.set_insertion_point(stolen_done_bb);
                jb.cond_br(module->create_constant_one(Type::of<bool>()),
                           join_suspend_bb, join_resume_bb);
            }
            {
                xir::XIRBuilder jsb;
                jsb.set_insertion_point(join_suspend_bb);
                auto [bacc, bvals] = make_parent_bridge_slots(false, true);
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

        // Outline only the scheduler domains that actually need an
        // independent frame. No source-level task helper exists to undo.
        for (size_t jm = first_child_idx; jm < num_jobs; ++jm) {
            build_child_domain(module, site_desc, site_desc.jobs[jm],
                               site_out.site_index, site_out.jobs[jm - first_child_idx],
                               after_spawn_bb, top_root_arguments, source_arguments,
                               capture_leaves, token_allocator);
        }
        spawn->remove_self();
        // Drop every reference before unlinking blocks, including back
        // edges, nested completion targets, and uses of root arguments.
        for (size_t jm = first_child_idx; jm < num_jobs; ++jm) {
            for (auto *bb : site_desc.jobs[jm].blocks) {
                for (auto *inst : bb->instructions()) { inst->set_operands({}); }
            }
            for (auto *bb : site_desc.jobs[jm].blocks) { bb->remove_self(); }
            for (auto *local : site_desc.jobs[jm].locals) {
                if (local->use_list().empty()) { local->remove_self(); }
            }
        }

        if (steal_first) { lower_adopted_tasks(); }
    }

    if (adopted || !result.sites.empty()) { erase_dead_callables(module, coro_func); }
    return result;
}

}// namespace luisa::compute::detail
