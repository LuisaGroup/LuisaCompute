// Variable Naming

#include "../hlsl_codegen.h"
#include "../codegen_stack_data.h"

namespace lc::hlsl {

// Get variable name by components
void CodegenUtility::GetVariableName(Function f, Variable::Tag type, uint id, vstd::StringBuilder &str) {
    switch (type) {
        case Variable::Tag::BLOCK_ID:
            LUISA_ASSERT(!opt->isRaster, "block id only allowed in compute shader");
            str << "grpId"sv;
            break;
        case Variable::Tag::DISPATCH_ID:
            LUISA_ASSERT(!opt->isRaster, "dispatch id only allowed in compute shader");
            str << "dspId"sv;
            break;
        case Variable::Tag::THREAD_ID:
            LUISA_ASSERT(!opt->isRaster, "thread id only allowed in compute shader");
            str << "thdId"sv;
            break;
        case Variable::Tag::DISPATCH_SIZE:
            LUISA_ASSERT(!opt->isRaster, "dispatch_size only allowed in compute shader");
            if (opt->funcType == CodegenStackData::FuncType::Kernel) {
                if (opt->isSpirv)
                    str << "dsp_c.v.xyz"sv;
                else
                    str << "dsp_c.xyz"sv;
            } else {
                str << "dsp_c"sv;
            }
            break;
        case Variable::Tag::KERNEL_ID:
            if (opt->isRaster) {
                str << "primId"sv;
            } else {
                if (opt->funcType != CodegenStackData::FuncType::Callable) {
                    if (opt->isSpirv)
                        str << "dsp_c.v.w"sv;
                    else
                        str << "dsp_c.w"sv;
                } else {
                    str << "ker"sv;
                }
            }
            break;
        case Variable::Tag::RASTER_OBJECT_ID:
            LUISA_ASSERT(opt->isRaster, "object id only allowed in raster shader");
            if (opt->funcType != CodegenStackData::FuncType::Callable) {
                if (opt->isSpirv)
                    str << "obj_id.v"sv;
                else
                    str << "obj_id"sv;
            } else {
                str << "ker"sv;
            }

            break;
        case Variable::Tag::RASTER_BARYCENTRICS:
            LUISA_ASSERT(opt->isRaster, "barycentrics only allowed in raster shader");
            str << "bary"sv;
            opt->pixelUseBarycentric = true;
            break;
        case Variable::Tag::RASTER_FRONT_FACING:
            LUISA_ASSERT(opt->isRaster, "front-facing only allowed in raster shader");
            str << "front_facing"sv;
            opt->pixelUseFrontFacing = true;
            break;
        case Variable::Tag::RASTER_BASE_INSTANCE:
            LUISA_NOT_IMPLEMENTED("Raster base-instance input requires Shader Model 6.8, but the HLSL raster backend targets Shader Model 6.5.");
          case Variable::Tag::WARP_LANE_COUNT:
              // HLSL wave intrinsics are SM 6.0+ and stage-legal in vertex, pixel
              // and compute shaders (`WaveGetLaneCount` -> dx.op.waveGetLaneCount).
              // Wave intrinsics are legal inside helper functions/callables as
              // well; there are no predeclared `_wrpct`/`_wrpid` locals, so emit
              // the HLSL wave query directly in every function context.
              str << "WaveGetLaneCount()"sv;
              break;
            case Variable::Tag::WARP_LANE_ID:
                // Legal in vertex/pixel/compute stages (dx.op.waveGetLaneIndex).
                str << "WaveGetLaneIndex()"sv;
                break;
          case Variable::Tag::SUBGROUP_COUNT: {
              LUISA_ASSERT(!opt->isRaster, "subgroup ops only allowed in compute shader");
              auto block_size = opt->kernel.block_size();
              auto threads = uint64_t{block_size.x} * uint64_t{block_size.y} *
                             uint64_t{block_size.z};
              str << "_subgroup_count("sv;
              vstd::to_string(threads, str);
              str << "u)"sv;
              break;
          }
          case Variable::Tag::SUBGROUP_ID: {
              LUISA_ASSERT(!opt->isRaster, "subgroup ops only allowed in compute shader");
              auto block_size = opt->kernel.block_size();
              // Flattened thread index inside the thread group built from
              // `SV_GroupThreadId` (`thdId`); x varies fastest, matching D3D's
              // `SV_GroupIndex` ordering.
              auto by = uint64_t{block_size.x} * uint64_t{block_size.y};
              str << "_subgroup_id((((thdId.z*"sv;
              vstd::to_string(by, str);
              str << "u)+thdId.y*"sv;
              vstd::to_string(uint64_t{block_size.x}, str);
              str << "u)+thdId.x))"sv;
              break;
          }
            case Variable::Tag::WARP_LANE_MASK_EQ:
                // Derived from WaveGetLaneIndex/Count: legal in VS/PS/CS.
                str << "_warp_lane_mask_eq()"sv;
                break;
            case Variable::Tag::WARP_LANE_MASK_GE:
                str << "_warp_lane_mask_ge()"sv;
                break;
            case Variable::Tag::WARP_LANE_MASK_GT:
                str << "_warp_lane_mask_gt()"sv;
                break;
            case Variable::Tag::WARP_LANE_MASK_LE:
                str << "_warp_lane_mask_le()"sv;
                break;
            case Variable::Tag::WARP_LANE_MASK_LT:
                str << "_warp_lane_mask_lt()"sv;
                break;
        case Variable::Tag::LOCAL:
            switch (opt->funcType) {
                case CodegenStackData::FuncType::Kernel:
                case CodegenStackData::FuncType::Vert:
                    if (id == opt->appdataId) {
                        str << "vv"sv;
                    } else {

                        if (opt->arguments.find(id) != opt->arguments.end()) {
                            id += opt->argOffset;
                            str << "a.l"sv;
                        } else {
                            auto custom_name = f.get_variable_name(id);
                            if (!custom_name.empty())
                                str << custom_name << '_';
                            str << 'l';
                        }
                        vstd::to_string(id, str);
                    }
                    break;
                case CodegenStackData::FuncType::Pixel: {
                    auto ite = opt->arguments.find(id);
                    if (ite == opt->arguments.end()) {
                        auto custom_name = f.get_variable_name(id);
                        if (!custom_name.empty())
                            str << custom_name << '_';
                        str << 'l';
                        vstd::to_string(id, str);
                    } else {
                        if (ite->second == 0) {
                            if (opt->pixelFirstArgIsStruct) {
                                str << 'p';
                            } else {
                                str << "p.v0"sv;
                            }
                        } else {
                            id += opt->argOffset;
                            str << "a.l"sv;
                            vstd::to_string(id, str);
                        }
                    }
                } break;
                default: {
                    auto custom_name = f.get_variable_name(id);
                    if (!custom_name.empty())
                        str << custom_name << '_';
                    str << 'l';
                    vstd::to_string(id, str);
                }
            }
            break;
        case Variable::Tag::SHARED: {
            auto custom_name = f.get_variable_name(id);
            str << custom_name;
            str << "_s";
            vstd::to_string(f.hash(), str);
            str << '_';
            vstd::to_string(id, str);
        } break;
        case Variable::Tag::REFERENCE: {
            auto custom_name = f.get_variable_name(id);
            if (!custom_name.empty())
                str << custom_name << '_';
            str << 'r';
            vstd::to_string(id, str);
        } break;
        case Variable::Tag::BUFFER: {
            auto custom_name = f.get_variable_name(id);
            str << custom_name;
            str << "_b"sv;
            id += opt->argOffset;
            vstd::to_string(id, str);
        } break;
        case Variable::Tag::TEXTURE: {
            auto custom_name = f.get_variable_name(id);
            str << custom_name;
            str << "_t"sv;
            id += opt->argOffset;
            vstd::to_string(id, str);
        } break;
        case Variable::Tag::BINDLESS_ARRAY: {
            auto custom_name = f.get_variable_name(id);
            str << custom_name;
            str << "_ba"sv;
            id += opt->argOffset;
            vstd::to_string(id, str);
        } break;
        case Variable::Tag::ACCEL: {
            auto custom_name = f.get_variable_name(id);
            str << custom_name;
            str << "_ac"sv;
            id += opt->argOffset;
            vstd::to_string(id, str);
        } break;
        default: {
            auto custom_name = f.get_variable_name(id);
            if (!custom_name.empty())
                str << custom_name << '_';
            str << 'v';
            vstd::to_string(id, str);
        } break;
    }
}

// Get variable name from variable object
void CodegenUtility::GetVariableName(Function f, Variable const &type, vstd::StringBuilder &str) {
    GetVariableName(f, type.tag(), type.uid(), str);
}

}// namespace lc::hlsl
