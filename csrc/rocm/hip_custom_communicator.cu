#include "ops.h"

#include "hip_custom_communicator/open.cuh"
#include "hip_custom_communicator/register_graph.cuh"
#include "hip_custom_communicator/release_graph.cuh"
#include "hip_custom_communicator/close.cuh"
#include "hip_custom_communicator/inspect.cuh"

#include "hip_custom_communicator/all_reduce.cuh"
#include "hip_custom_communicator/all_reduce_add_rms_norm.cuh"
#include "hip_custom_communicator/all_reduce_add_attn_res_rms_norm.cuh"
