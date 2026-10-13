#define WP_NO_BFLOAT16

#define WP_TILE_BLOCK_DIM 256
#define WP_NO_CRT
#include "builtin.h"

// Map wp.breakpoint() to a device brkpt at the call site so cuda-gdb attributes the stop to the generated .cu line
#if defined(__CUDACC__) && !defined(_MSC_VER)
#define __debugbreak() __brkpt()
#endif

// avoid namespacing of float type for casting to float type, this is to avoid wp::float(x), which is not valid in C++
#define float(x) cast_float(x)
#define adj_float(x, adj_x, adj_ret) adj_cast_float(x, adj_x, adj_ret)

#define int(x) cast_int(x)
#define adj_int(x, adj_x, adj_ret) adj_cast_int(x, adj_x, adj_ret)

#define builtin_tid1d() wp::tid(_idx, dim)
#define builtin_tid2d(x, y) wp::tid(x, y, _idx, dim)
#define builtin_tid3d(x, y, z) wp::tid(x, y, z, _idx, dim)
#define builtin_tid4d(x, y, z, w) wp::tid(x, y, z, w, _idx, dim)

#define builtin_block_dim() wp::block_dim()


// /home/zhengqi-sun/Documents/Codex/2026-09-29/new-chat/experiments/current-version-all-scenes-20261010/workspace/gpu/runtime/gpu_grid.py:9
static CUDA_CALLABLE bool finite_0(
    wp::vec_t<3, wp::float64> var_p)
{
    //---------
    // primal vars
    bool var_0;
    const wp::int32 var_1 = 0;
    wp::float64 var_2;
    bool var_3;
    const wp::int32 var_4 = 1;
    wp::float64 var_5;
    bool var_6;
    const wp::int32 var_7 = 2;
    wp::float64 var_8;
    bool var_9;
    //---------
    // forward
    // def finite(p:wp.vec3d):                                                                <L 10>
    // return wp.isfinite(p[0]) and wp.isfinite(p[1]) and wp.isfinite(p[2])                   <L 11>
    var_2 = wp::extract(var_p, var_1);
    var_3 = wp::isfinite(var_2);
    var_0 = var_3;
    if (var_0) {
        var_5 = wp::extract(var_p, var_4);
        var_6 = wp::isfinite(var_5);
        var_0 = var_0 && var_6;
    }
    if (var_0) {
        var_8 = wp::extract(var_p, var_7);
        var_9 = wp::isfinite(var_8);
        var_0 = var_0 && var_9;
    }
    return var_0;
}


// /home/zhengqi-sun/Documents/Codex/2026-09-29/new-chat/experiments/current-version-all-scenes-20261010/workspace/gpu/runtime/gpu_grid.py:9
static CUDA_CALLABLE void adj_finite_0(
    wp::vec_t<3, wp::float64> var_p,
    wp::vec_t<3, wp::float64> & adj_p,
    bool & adj_ret)
{
	// reverse mode disabled (module option "enable_backward" is False or no dependent kernel found with "enable_backward")
}



extern "C" __global__ void rows_2b586b62_cuda_kernel_forward(
    wp::launch_bounds_t<1> dim,
    wp::array_t<wp::int64> var_values,
    wp::array_t<wp::int64> var_prefix)
{
    wp::tile_shared_storage_t tile_mem;

    for (size_t _idx = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) + static_cast<size_t>(threadIdx.x);
         _idx < dim.size;
         _idx += static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x))
    {
            // reset shared memory allocator
        wp::tile_shared_storage_t::init();

        //---------
        // primal vars
        wp::int32 var_0;
        wp::int64 var_1;
        wp::shape_t* var_2;
        const wp::int32 var_3 = 1;
        wp::int32 var_4;
        wp::shape_t var_5;
        wp::range_t var_6;
        wp::int32 var_7;
        wp::int64* var_8;
        wp::int64 var_9;
        wp::int64 var_10;
        const wp::int32 var_11 = 1;
        wp::int32 var_12;
        const wp::int32 var_13 = 1;
        wp::int32 var_14;
        //---------
        // forward
        // def rows(values:wp.array2d(dtype=wp.int64),prefix:wp.array2d(dtype=wp.int64)):         <L 31>
        // y=wp.tid();total=wp.int64(0)                                                           <L 32>
        var_0 = builtin_tid1d();
        var_1 = 0ll;
        // for x in range(values.shape[1]):                                                       <L 33>
        var_2 = &(var_values.shape);
        var_5 = wp::load(var_2);
        var_4 = wp::extract(var_5, var_3);
        var_6 = wp::range(var_4);
        start_for_0:;
            if (iter_cmp(var_6) == 0) goto end_for_0;
            var_7 = wp::iter_next(var_6);
            // total+=values[y,x];prefix[y+1,x+1]=total                                           <L 34>
            var_8 = wp::address(var_values, var_0, var_7);
            var_10 = wp::load(var_8);
            var_9 = wp::add(var_1, var_10);
            var_12 = wp::add(var_0, var_11);
            var_14 = wp::add(var_7, var_13);
            wp::array_store(var_prefix, var_12, var_14, var_9);
            wp::assign(var_1, var_9);
            goto start_for_0;
        end_for_0:;
    }
}



extern "C" __global__ void columns_0635c04c_cuda_kernel_forward(
    wp::launch_bounds_t<1> dim,
    wp::array_t<wp::int64> var_prefix)
{
    wp::tile_shared_storage_t tile_mem;

    for (size_t _idx = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) + static_cast<size_t>(threadIdx.x);
         _idx < dim.size;
         _idx += static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x))
    {
            // reset shared memory allocator
        wp::tile_shared_storage_t::init();

        //---------
        // primal vars
        wp::int32 var_0;
        wp::int64 var_1;
        wp::shape_t* var_2;
        const wp::int32 var_3 = 0;
        wp::int32 var_4;
        wp::shape_t var_5;
        const wp::int32 var_6 = 1;
        wp::range_t var_7;
        wp::int32 var_8;
        const wp::int32 var_9 = 1;
        wp::int32 var_10;
        wp::int64* var_11;
        wp::int64 var_12;
        wp::int64 var_13;
        const wp::int32 var_14 = 1;
        wp::int32 var_15;
        //---------
        // forward
        // def columns(prefix:wp.array2d(dtype=wp.int64)):                                        <L 37>
        // x=wp.tid();total=wp.int64(0)                                                           <L 38>
        var_0 = builtin_tid1d();
        var_1 = 0ll;
        // for y in range(1,prefix.shape[0]):                                                     <L 39>
        var_2 = &(var_prefix.shape);
        var_5 = wp::load(var_2);
        var_4 = wp::extract(var_5, var_3);
        var_7 = wp::range(var_6, var_4);
        start_for_0:;
            if (iter_cmp(var_7) == 0) goto end_for_0;
            var_8 = wp::iter_next(var_7);
            // total+=prefix[y,x+1];prefix[y,x+1]=total                                           <L 40>
            var_10 = wp::add(var_0, var_9);
            var_11 = wp::address(var_prefix, var_8, var_10);
            var_13 = wp::load(var_11);
            var_12 = wp::add(var_1, var_13);
            var_15 = wp::add(var_0, var_14);
            wp::array_store(var_prefix, var_8, var_15, var_12);
            wp::assign(var_1, var_12);
            goto start_for_0;
        end_for_0:;
    }
}



extern "C" __global__ void project_c041ae05_cuda_kernel_forward(
    wp::launch_bounds_t<1> dim,
    wp::array_t<wp::vec_t<3, wp::float64>> var_corners,
    wp::array_t<wp::float64> var_areas,
    wp::vec_t<3, wp::float64> var_eye,
    wp::mat_t<3, 3, wp::float64> var_rotation,
    wp::float64 var_focal,
    wp::int32 var_width,
    wp::int32 var_height,
    wp::array_t<wp::int64> var_prefix,
    wp::array_t<wp::int32> var_result,
    wp::array_t<wp::int32> var_ambiguous)
{
    wp::tile_shared_storage_t tile_mem;

    for (size_t _idx = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) + static_cast<size_t>(threadIdx.x);
         _idx < dim.size;
         _idx += static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x))
    {
            // reset shared memory allocator
        wp::tile_shared_storage_t::init();

        //---------
        // primal vars
        wp::int32 var_0;
        const bool var_1 = true;
        wp::float64 var_2;
        wp::float64 var_3;
        wp::float64 var_4;
        wp::float64 var_5;
        bool var_6;
        wp::float64* var_7;
        bool var_8;
        wp::float64 var_9;
        bool var_10;
        wp::float64* var_11;
        wp::float64 var_12;
        bool var_13;
        wp::float64 var_14;
        const bool var_15 = false;
        bool var_16;
        wp::shape_t* var_17;
        const wp::int32 var_18 = 1;
        wp::int32 var_19;
        wp::shape_t var_20;
        wp::range_t var_21;
        wp::int32 var_22;
        wp::mat_t<3, 3, wp::float64> var_23;
        wp::vec_t<3, wp::float64>* var_24;
        wp::vec_t<3, wp::float64> var_25;
        wp::vec_t<3, wp::float64> var_26;
        wp::vec_t<3, wp::float64> var_27;
        const wp::int32 var_28 = 2;
        wp::float64 var_29;
        wp::float64 var_30;
        bool var_31;
        bool var_32;
        bool var_33;
        wp::float64 var_34;
        bool var_35;
        const bool var_36 = false;
        bool var_37;
        wp::float64 var_38;
        const wp::int32 var_39 = 1;
        wp::int32 var_40;
        wp::float64 var_41;
        wp::float64 var_42;
        const wp::int32 var_43 = 0;
        wp::float64 var_44;
        wp::float64 var_45;
        wp::float64 var_46;
        wp::float64 var_47;
        wp::float64 var_48;
        const wp::int32 var_49 = 1;
        wp::int32 var_50;
        wp::float64 var_51;
        wp::float64 var_52;
        const wp::int32 var_53 = 1;
        wp::float64 var_54;
        wp::float64 var_55;
        wp::float64 var_56;
        wp::float64 var_57;
        bool var_58;
        bool var_59;
        bool var_60;
        bool var_61;
        bool var_62;
        wp::float64 var_63;
        bool var_64;
        wp::float64 var_65;
        bool var_66;
        const wp::int32 var_67 = 1;
        wp::int32 var_68;
        wp::float64 var_69;
        bool var_70;
        const wp::int32 var_71 = 1;
        wp::int32 var_72;
        wp::float64 var_73;
        bool var_74;
        const bool var_75 = false;
        bool var_76;
        wp::float64 var_77;
        wp::float64 var_78;
        wp::float64 var_79;
        wp::float64 var_80;
        bool var_81;
        bool var_82;
        bool var_83;
        bool var_84;
        wp::float64 var_85;
        wp::float64 var_86;
        wp::float64 var_87;
        wp::float64 var_88;
        bool var_89;
        wp::float64 var_90;
        wp::float64 var_91;
        wp::float64 var_92;
        wp::float64 var_93;
        bool var_94;
        const wp::int32 var_95 = 0;
        const wp::int32 var_96 = 1;
        wp::int32 var_97;
        const wp::int32 var_98 = -1;
        wp::float64 var_99;
        wp::int32 var_100;
        wp::float64 var_101;
        wp::int32 var_102;
        wp::float64 var_103;
        wp::int32 var_104;
        const wp::int32 var_105 = 1;
        wp::int32 var_106;
        wp::float64 var_107;
        wp::int32 var_108;
        const wp::int32 var_109 = 1;
        wp::int32 var_110;
        wp::int64* var_111;
        wp::int64* var_112;
        wp::int64 var_113;
        wp::int64 var_114;
        wp::int64 var_115;
        wp::int64* var_116;
        wp::int64 var_117;
        wp::int64 var_118;
        wp::int64* var_119;
        wp::int64 var_120;
        wp::int64 var_121;
        wp::int64 var_122;
        bool var_123;
        const wp::int32 var_124 = 0;
        //---------
        // forward
        // def project(corners:wp.array2d(dtype=wp.vec3d),areas:wp.array(dtype=wp.float64),eye:wp.vec3d,       <L 43>
        // cell=wp.tid();valid=True;low_x=wp.float64(1.e9);low_y=wp.float64(1.e9);hi_x=wp.float64(-1.e9);hi_y=wp.float64(-1.e9)       <L 46>
        var_0 = builtin_tid1d();
        var_2 = 1000000000.0;
        var_3 = 1000000000.0;
        var_4 = -1000000000.0;
        var_5 = -1000000000.0;
        // if not wp.isfinite(areas[cell]) or areas[cell]<=wp.float64(0.):valid=False             <L 47>
        var_7 = wp::address(var_areas, var_0);
        var_9 = wp::load(var_7);
        var_8 = wp::isfinite(var_9);
        var_10 = wp::unot(var_8);
        var_6 = var_10;
        if (!var_6) {
            var_11 = wp::address(var_areas, var_0);
            var_12 = 0.0;
            var_14 = wp::load(var_11);
            var_13 = (var_14 <= var_12);
            var_6 = var_6 || var_13;
        }
        if (var_6) {
        }
        var_16 = wp::where(var_6, var_15, var_1);
        // for j in range(corners.shape[1]):                                                      <L 48>
        var_17 = &(var_corners.shape);
        var_20 = wp::load(var_17);
        var_19 = wp::extract(var_20, var_18);
        var_21 = wp::range(var_19);
        start_for_0:;
            if (iter_cmp(var_21) == 0) goto end_for_0;
            var_22 = wp::iter_next(var_21);
            // p=wp.transpose(rotation)*(corners[cell,j]-eye);depth=-p[2]                         <L 49>
            var_23 = wp::transpose(var_rotation);
            var_24 = wp::address(var_corners, var_0, var_22);
            var_26 = wp::load(var_24);
            var_25 = wp::sub(var_26, var_eye);
            var_27 = wp::mul(var_23, var_25);
            var_29 = wp::extract(var_27, var_28);
            var_30 = wp::neg(var_29);
            // if not finite(p) or depth<=wp.float64(0.):valid=False                              <L 50>
            var_32 = finite_0(var_27);
            var_33 = wp::unot(var_32);
            var_31 = var_33;
            if (!var_31) {
                var_34 = 0.0;
                var_35 = (var_30 <= var_34);
                var_31 = var_31 || var_35;
            }
            if (var_31) {
            }
            var_37 = wp::where(var_31, var_36, var_16);
            // x=wp.float64(.5)*wp.float64(width-1)+focal*p[0]/depth                              <L 51>
            var_38 = 0.5;
            var_40 = wp::sub(var_width, var_39);
            var_41 = wp::float64(var_40);
            var_42 = wp::mul(var_38, var_41);
            var_44 = wp::extract(var_27, var_43);
            var_45 = wp::mul(var_focal, var_44);
            var_46 = wp::div(var_45, var_30);
            var_47 = wp::add(var_42, var_46);
            // y=wp.float64(.5)*wp.float64(height-1)-focal*p[1]/depth                             <L 52>
            var_48 = 0.5;
            var_50 = wp::sub(var_height, var_49);
            var_51 = wp::float64(var_50);
            var_52 = wp::mul(var_48, var_51);
            var_54 = wp::extract(var_27, var_53);
            var_55 = wp::mul(var_focal, var_54);
            var_56 = wp::div(var_55, var_30);
            var_57 = wp::sub(var_52, var_56);
            // if not wp.isfinite(x) or not wp.isfinite(y) or x<wp.float64(0.) or y<wp.float64(0.) or x>wp.float64(width-1) or y>wp.float64(height-1):valid=False       <L 53>
            var_59 = wp::isfinite(var_47);
            var_60 = wp::unot(var_59);
            var_58 = var_60;
            if (!var_58) {
                var_61 = wp::isfinite(var_57);
                var_62 = wp::unot(var_61);
                var_58 = var_58 || var_62;
            }
            if (!var_58) {
                var_63 = 0.0;
                var_64 = (var_47 < var_63);
                var_58 = var_58 || var_64;
            }
            if (!var_58) {
                var_65 = 0.0;
                var_66 = (var_57 < var_65);
                var_58 = var_58 || var_66;
            }
            if (!var_58) {
                var_68 = wp::sub(var_width, var_67);
                var_69 = wp::float64(var_68);
                var_70 = (var_47 > var_69);
                var_58 = var_58 || var_70;
            }
            if (!var_58) {
                var_72 = wp::sub(var_height, var_71);
                var_73 = wp::float64(var_72);
                var_74 = (var_57 > var_73);
                var_58 = var_58 || var_74;
            }
            if (var_58) {
            }
            var_76 = wp::where(var_58, var_75, var_37);
            // low_x=wp.min(low_x,x);low_y=wp.min(low_y,y);hi_x=wp.max(hi_x,x);hi_y=wp.max(hi_y,y)       <L 54>
            var_77 = wp::min(var_2, var_47);
            var_78 = wp::min(var_3, var_57);
            var_79 = wp::max(var_4, var_47);
            var_80 = wp::max(var_5, var_57);
            // if wp.isfinite(x) and wp.isfinite(y) and (wp.abs(x-wp.round(x))<wp.float64(1.e-10) or wp.abs(y-wp.round(y))<wp.float64(1.e-10)):       <L 55>
            var_82 = wp::isfinite(var_47);
            var_81 = var_82;
            if (var_81) {
                var_83 = wp::isfinite(var_57);
                var_81 = var_81 && var_83;
            }
            if (var_81) {
                var_85 = wp::round(var_47);
                var_86 = wp::sub(var_47, var_85);
                var_87 = wp::abs(var_86);
                var_88 = 1e-10;
                var_89 = (var_87 < var_88);
                var_84 = var_89;
                if (!var_84) {
                    var_90 = wp::round(var_57);
                    var_91 = wp::sub(var_57, var_90);
                    var_92 = wp::abs(var_91);
                    var_93 = 1e-10;
                    var_94 = (var_92 < var_93);
                    var_84 = var_84 || var_94;
                }
                var_81 = var_81 && var_84;
            }
            if (var_81) {
                // wp.atomic_max(ambiguous,0,1)                                                   <L 56>
                var_97 = wp::atomic_max(var_ambiguous, var_95, var_96);
            }
            wp::assign(var_16, var_76);
            wp::assign(var_2, var_77);
            wp::assign(var_3, var_78);
            wp::assign(var_4, var_79);
            wp::assign(var_5, var_80);
            goto start_for_0;
        end_for_0:;
        // result[cell]=-1                                                                        <L 57>
        wp::array_store(var_result, var_0, var_98);
        // if valid:                                                                              <L 58>
        if (var_16) {
            // left=int(wp.floor(low_x));top=int(wp.floor(low_y));right=int(wp.ceil(hi_x))+1;bottom=int(wp.ceil(hi_y))+1       <L 59>
            var_99 = wp::floor(var_2);
            var_100 = wp::int(var_99);
            var_101 = wp::floor(var_3);
            var_102 = wp::int(var_101);
            var_103 = wp::ceil(var_4);
            var_104 = wp::int(var_103);
            var_106 = wp::add(var_104, var_105);
            var_107 = wp::ceil(var_5);
            var_108 = wp::int(var_107);
            var_110 = wp::add(var_108, var_109);
            // bad=prefix[bottom,right]-prefix[top,right]-prefix[bottom,left]+prefix[top,left]       <L 60>
            var_111 = wp::address(var_prefix, var_110, var_106);
            var_112 = wp::address(var_prefix, var_102, var_106);
            var_114 = wp::load(var_111);
            var_115 = wp::load(var_112);
            var_113 = wp::sub(var_114, var_115);
            var_116 = wp::address(var_prefix, var_110, var_100);
            var_118 = wp::load(var_116);
            var_117 = wp::sub(var_113, var_118);
            var_119 = wp::address(var_prefix, var_102, var_100);
            var_121 = wp::load(var_119);
            var_120 = wp::add(var_117, var_121);
            // if bad==wp.int64(0):result[cell]=0                                                 <L 61>
            var_122 = 0ll;
            var_123 = (var_120 == var_122);
            if (var_123) {
                wp::array_store(var_result, var_0, var_124);
            }
        }
    }
}



extern "C" __global__ void occupancy_bc87177e_cuda_kernel_forward(
    wp::launch_bounds_t<2> dim,
    wp::array_t<wp::vec_t<3, wp::float64>> var_cloud,
    wp::array_t<wp::vec_t<3, wp::float64>> var_rgb,
    wp::array_t<wp::int32> var_mask,
    wp::vec_t<3, wp::float64> var_center,
    wp::vec_t<3, wp::float64> var_normal,
    wp::vec_t<3, wp::float64> var_origin,
    wp::vec_t<3, wp::float64> var_u,
    wp::vec_t<3, wp::float64> var_v,
    wp::array_t<wp::vec_t<2, wp::float64>> var_polygon,
    wp::array_t<wp::vec_t<2, wp::float64>> var_edges,
    wp::vec_t<2, wp::float64> var_upper,
    wp::float64 var_resolution,
    wp::array_t<wp::int64> var_lookup,
    wp::array_t<wp::vec_t<3, wp::float64>> var_low,
    wp::array_t<wp::vec_t<3, wp::float64>> var_high,
    wp::array_t<wp::vec_t<3, wp::float64>> var_colors,
    wp::float64 var_color_tol,
    wp::array_t<wp::int32> var_result,
    wp::array_t<wp::int32> var_ambiguous)
{
    wp::tile_shared_storage_t tile_mem;

    for (size_t _idx = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) + static_cast<size_t>(threadIdx.x);
         _idx < dim.size;
         _idx += static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x))
    {
            // reset shared memory allocator
        wp::tile_shared_storage_t::init();

        //---------
        // primal vars
        wp::int32 var_0;
        wp::int32 var_1;
        wp::int32* var_2;
        const wp::int32 var_3 = 1;
        bool var_4;
        wp::int32 var_5;
        wp::vec_t<3, wp::float64>* var_6;
        wp::vec_t<3, wp::float64> var_7;
        wp::vec_t<3, wp::float64> var_8;
        wp::vec_t<3, wp::float64>* var_9;
        wp::vec_t<3, wp::float64> var_10;
        wp::vec_t<3, wp::float64> var_11;
        const wp::int32 var_12 = 0;
        wp::float64 var_13;
        const wp::int32 var_14 = 1;
        wp::float64 var_15;
        const wp::int32 var_16 = 2;
        wp::float64 var_17;
        wp::float64 var_18;
        wp::float64 var_19;
        wp::vec_t<3, wp::float64> var_20;
        wp::vec_t<3, wp::float64> var_21;
        const wp::int32 var_22 = 0;
        wp::float64 var_23;
        const wp::int32 var_24 = 1;
        wp::float64 var_25;
        const wp::int32 var_26 = 2;
        wp::float64 var_27;
        wp::float64 var_28;
        wp::float64 var_29;
        wp::float64 var_30;
        wp::float64 var_31;
        wp::vec_t<3, wp::float64> var_32;
        const wp::int32 var_33 = -1;
        wp::int32 var_34;
        wp::shape_t* var_35;
        const wp::int32 var_36 = 0;
        wp::int32 var_37;
        wp::shape_t var_38;
        wp::range_t var_39;
        wp::int32 var_40;
        const bool var_41 = true;
        const wp::int32 var_42 = 0;
        bool var_43;
        wp::float64 var_44;
        wp::vec_t<3, wp::float64>* var_45;
        wp::float64 var_46;
        wp::vec_t<3, wp::float64> var_47;
        wp::float64 var_48;
        wp::float64 var_49;
        bool var_50;
        wp::float64 var_51;
        wp::vec_t<3, wp::float64>* var_52;
        wp::float64 var_53;
        wp::vec_t<3, wp::float64> var_54;
        wp::float64 var_55;
        wp::float64 var_56;
        bool var_57;
        const bool var_58 = false;
        bool var_59;
        bool var_60;
        wp::float64 var_61;
        wp::vec_t<3, wp::float64>* var_62;
        wp::float64 var_63;
        wp::vec_t<3, wp::float64> var_64;
        wp::float64 var_65;
        wp::float64 var_66;
        wp::float64 var_67;
        wp::float64 var_68;
        wp::float64 var_69;
        bool var_70;
        wp::float64 var_71;
        wp::vec_t<3, wp::float64>* var_72;
        wp::float64 var_73;
        wp::vec_t<3, wp::float64> var_74;
        wp::float64 var_75;
        wp::float64 var_76;
        wp::float64 var_77;
        wp::float64 var_78;
        wp::float64 var_79;
        bool var_80;
        const wp::int32 var_81 = 0;
        const wp::int32 var_82 = 1;
        wp::int32 var_83;
        const wp::int32 var_84 = 1;
        bool var_85;
        wp::float64 var_86;
        wp::vec_t<3, wp::float64>* var_87;
        wp::float64 var_88;
        wp::vec_t<3, wp::float64> var_89;
        wp::float64 var_90;
        wp::float64 var_91;
        bool var_92;
        wp::float64 var_93;
        wp::vec_t<3, wp::float64>* var_94;
        wp::float64 var_95;
        wp::vec_t<3, wp::float64> var_96;
        wp::float64 var_97;
        wp::float64 var_98;
        bool var_99;
        const bool var_100 = false;
        bool var_101;
        bool var_102;
        wp::float64 var_103;
        wp::vec_t<3, wp::float64>* var_104;
        wp::float64 var_105;
        wp::vec_t<3, wp::float64> var_106;
        wp::float64 var_107;
        wp::float64 var_108;
        wp::float64 var_109;
        wp::float64 var_110;
        wp::float64 var_111;
        bool var_112;
        wp::float64 var_113;
        wp::vec_t<3, wp::float64>* var_114;
        wp::float64 var_115;
        wp::vec_t<3, wp::float64> var_116;
        wp::float64 var_117;
        wp::float64 var_118;
        wp::float64 var_119;
        wp::float64 var_120;
        wp::float64 var_121;
        bool var_122;
        const wp::int32 var_123 = 0;
        const wp::int32 var_124 = 1;
        wp::int32 var_125;
        const wp::int32 var_126 = 2;
        bool var_127;
        wp::float64 var_128;
        wp::vec_t<3, wp::float64>* var_129;
        wp::float64 var_130;
        wp::vec_t<3, wp::float64> var_131;
        wp::float64 var_132;
        wp::float64 var_133;
        bool var_134;
        wp::float64 var_135;
        wp::vec_t<3, wp::float64>* var_136;
        wp::float64 var_137;
        wp::vec_t<3, wp::float64> var_138;
        wp::float64 var_139;
        wp::float64 var_140;
        bool var_141;
        const bool var_142 = false;
        bool var_143;
        bool var_144;
        wp::float64 var_145;
        wp::vec_t<3, wp::float64>* var_146;
        wp::float64 var_147;
        wp::vec_t<3, wp::float64> var_148;
        wp::float64 var_149;
        wp::float64 var_150;
        wp::float64 var_151;
        wp::float64 var_152;
        wp::float64 var_153;
        bool var_154;
        wp::float64 var_155;
        wp::vec_t<3, wp::float64>* var_156;
        wp::float64 var_157;
        wp::vec_t<3, wp::float64> var_158;
        wp::float64 var_159;
        wp::float64 var_160;
        wp::float64 var_161;
        wp::float64 var_162;
        wp::float64 var_163;
        bool var_164;
        const wp::int32 var_165 = 0;
        const wp::int32 var_166 = 1;
        wp::int32 var_167;
        wp::vec_t<3, wp::float64>* var_168;
        wp::vec_t<3, wp::float64> var_169;
        wp::vec_t<3, wp::float64> var_170;
        wp::float64 var_171;
        bool var_172;
        wp::vec_t<3, wp::float64>* var_173;
        bool var_174;
        wp::vec_t<3, wp::float64> var_175;
        bool var_176;
        wp::vec_t<3, wp::float64>* var_177;
        bool var_178;
        wp::vec_t<3, wp::float64> var_179;
        bool var_180;
        wp::vec_t<3, wp::float64>* var_181;
        bool var_182;
        wp::vec_t<3, wp::float64> var_183;
        bool var_184;
        const bool var_185 = false;
        bool var_186;
        bool var_187;
        const bool var_188 = false;
        bool var_189;
        wp::float64 var_190;
        wp::float64 var_191;
        wp::float64 var_192;
        bool var_193;
        const wp::int32 var_194 = 0;
        const wp::int32 var_195 = 1;
        wp::int32 var_196;
        const wp::int32 var_197 = -1;
        bool var_198;
        const wp::int32 var_199 = -2;
        wp::int32 var_200;
        const wp::int32 var_201 = 1;
        wp::int32 var_202;
        wp::int32 var_203;
        wp::int32 var_204;
        wp::vec_t<3, wp::float64> var_205;
        wp::float64 var_206;
        wp::vec_t<3, wp::float64> var_207;
        wp::vec_t<3, wp::float64> var_208;
        wp::vec_t<3, wp::float64> var_209;
        wp::float64 var_210;
        wp::float64 var_211;
        wp::vec_t<2, wp::float64> var_212;
        bool var_213;
        bool var_214;
        wp::float64 var_215;
        wp::float64 var_216;
        wp::float64 var_217;
        bool var_218;
        wp::shape_t* var_219;
        const wp::int32 var_220 = 0;
        wp::int32 var_221;
        wp::shape_t var_222;
        wp::range_t var_223;
        wp::int32 var_224;
        wp::vec_t<2, wp::float64>* var_225;
        wp::vec_t<2, wp::float64> var_226;
        wp::vec_t<2, wp::float64> var_227;
        wp::vec_t<2, wp::float64>* var_228;
        const wp::int32 var_229 = 0;
        wp::float64 var_230;
        wp::vec_t<2, wp::float64> var_231;
        const wp::int32 var_232 = 1;
        wp::float64 var_233;
        wp::float64 var_234;
        wp::vec_t<2, wp::float64>* var_235;
        const wp::int32 var_236 = 1;
        wp::float64 var_237;
        wp::vec_t<2, wp::float64> var_238;
        const wp::int32 var_239 = 0;
        wp::float64 var_240;
        wp::float64 var_241;
        wp::float64 var_242;
        wp::float64 var_243;
        bool var_244;
        const bool var_245 = false;
        bool var_246;
        wp::float64 var_247;
        wp::float64 var_248;
        wp::float64 var_249;
        wp::float64 var_250;
        bool var_251;
        const wp::int32 var_252 = 0;
        const wp::int32 var_253 = 1;
        wp::int32 var_254;
        const wp::int32 var_255 = 0;
        wp::float64 var_256;
        wp::float64 var_257;
        wp::float64 var_258;
        const wp::int32 var_259 = 0;
        wp::float64 var_260;
        wp::float64 var_261;
        const wp::int32 var_262 = 1;
        wp::float64 var_263;
        wp::float64 var_264;
        wp::float64 var_265;
        const wp::int32 var_266 = 1;
        wp::float64 var_267;
        wp::float64 var_268;
        bool var_269;
        wp::float64 var_270;
        wp::float64 var_271;
        wp::float64 var_272;
        wp::float64 var_273;
        wp::float64 var_274;
        wp::float64 var_275;
        bool var_276;
        wp::float64 var_277;
        wp::float64 var_278;
        wp::float64 var_279;
        wp::float64 var_280;
        wp::float64 var_281;
        wp::float64 var_282;
        bool var_283;
        const wp::int32 var_284 = 0;
        const wp::int32 var_285 = 1;
        wp::int32 var_286;
        wp::float64 var_287;
        wp::float64 var_288;
        wp::int32 var_289;
        wp::shape_t* var_290;
        const wp::int32 var_291 = 1;
        wp::int32 var_292;
        wp::shape_t var_293;
        const wp::int32 var_294 = 1;
        wp::int32 var_295;
        wp::int32 var_296;
        wp::float64 var_297;
        wp::float64 var_298;
        wp::int32 var_299;
        wp::shape_t* var_300;
        const wp::int32 var_301 = 0;
        wp::int32 var_302;
        wp::shape_t var_303;
        const wp::int32 var_304 = 1;
        wp::int32 var_305;
        wp::int32 var_306;
        wp::int64* var_307;
        wp::int64 var_308;
        wp::int64 var_309;
        bool var_310;
        const wp::int32 var_311 = 0;
        bool var_312;
        wp::shape_t* var_313;
        const wp::int32 var_314 = 0;
        wp::int32 var_315;
        wp::shape_t var_316;
        bool var_317;
        const wp::int32 var_318 = -1;
        wp::int32 var_319;
        const wp::int32 var_320 = 0;
        bool var_321;
        wp::int32 var_322;
        wp::int32 var_323;
        wp::int32 var_324;
        const wp::int32 var_325 = 0;
        wp::int32 var_326;
        bool var_327;
        const wp::int32 var_328 = 0;
        bool var_329;
        bool var_330;
        wp::int32 var_331;
        const wp::int32 var_332 = -1;
        wp::int32 var_333;
        //---------
        // forward
        // def occupancy(cloud:wp.array2d(dtype=wp.vec3d),rgb:wp.array2d(dtype=wp.vec3d),mask:wp.array2d(dtype=wp.int32),       <L 64>
        // y,x=wp.tid()                                                                           <L 69>
        builtin_tid2d(var_0, var_1);
        // if mask[y,x]==1:                                                                       <L 70>
        var_2 = wp::address(var_mask, var_0, var_1);
        var_5 = wp::load(var_2);
        var_4 = (var_5 == var_3);
        if (var_4) {
            // p=cloud[y,x];c=rgb[y,x]                                                            <L 71>
            var_6 = wp::address(var_cloud, var_0, var_1);
            var_8 = wp::load(var_6);
            var_7 = wp::copy(var_8);
            var_9 = wp::address(var_rgb, var_0, var_1);
            var_11 = wp::load(var_9);
            var_10 = wp::copy(var_11);
            // floor=wp.min(c[0],wp.min(c[1],c[2]));c=c-wp.vec3d(floor,floor,floor)               <L 72>
            var_13 = wp::extract(var_10, var_12);
            var_15 = wp::extract(var_10, var_14);
            var_17 = wp::extract(var_10, var_16);
            var_18 = wp::min(var_15, var_17);
            var_19 = wp::min(var_13, var_18);
            var_20 = wp::vec_t<3, wp::float64>(var_19, var_19, var_19);
            var_21 = wp::sub(var_10, var_20);
            // peak=wp.max(c[0],wp.max(c[1],c[2]));c=c/wp.max(peak,wp.float64(1.));label=wp.int32(-1)       <L 73>
            var_23 = wp::extract(var_21, var_22);
            var_25 = wp::extract(var_21, var_24);
            var_27 = wp::extract(var_21, var_26);
            var_28 = wp::max(var_25, var_27);
            var_29 = wp::max(var_23, var_28);
            var_30 = 1.0;
            var_31 = wp::max(var_29, var_30);
            var_32 = wp::div(var_21, var_31);
            var_34 = wp::int32(var_33);
            // for i in range(low.shape[0]):                                                      <L 74>
            var_35 = &(var_low.shape);
            var_38 = wp::load(var_35);
            var_37 = wp::extract(var_38, var_36);
            var_39 = wp::range(var_37);
            start_for_0:;
                if (iter_cmp(var_39) == 0) goto end_for_0;
                var_40 = wp::iter_next(var_39);
                // matched=True                                                                   <L 75>
                // for k in range(3):                                                             <L 76>
                // if p[k]<low[i][k]-wp.float64(1.e-9) or p[k]>high[i][k]+wp.float64(1.e-9):matched=False       <L 77>
                var_44 = wp::extract(var_7, var_42);
                var_45 = wp::address(var_low, var_40);
                var_47 = wp::load(var_45);
                var_46 = wp::extract(var_47, var_42);
                var_48 = 1e-09;
                var_49 = wp::sub(var_46, var_48);
                var_50 = (var_44 < var_49);
                var_43 = var_50;
                if (!var_43) {
                    var_51 = wp::extract(var_7, var_42);
                    var_52 = wp::address(var_high, var_40);
                    var_54 = wp::load(var_52);
                    var_53 = wp::extract(var_54, var_42);
                    var_55 = 1e-09;
                    var_56 = wp::add(var_53, var_55);
                    var_57 = (var_51 > var_56);
                    var_43 = var_43 || var_57;
                }
                if (var_43) {
                }
                var_59 = wp::where(var_43, var_58, var_41);
                // if wp.abs(p[k]-(low[i][k]-wp.float64(1.e-9)))<wp.float64(1.e-12) or wp.abs(p[k]-(high[i][k]+wp.float64(1.e-9)))<wp.float64(1.e-12):       <L 78>
                var_61 = wp::extract(var_7, var_42);
                var_62 = wp::address(var_low, var_40);
                var_64 = wp::load(var_62);
                var_63 = wp::extract(var_64, var_42);
                var_65 = 1e-09;
                var_66 = wp::sub(var_63, var_65);
                var_67 = wp::sub(var_61, var_66);
                var_68 = wp::abs(var_67);
                var_69 = 1e-12;
                var_70 = (var_68 < var_69);
                var_60 = var_70;
                if (!var_60) {
                    var_71 = wp::extract(var_7, var_42);
                    var_72 = wp::address(var_high, var_40);
                    var_74 = wp::load(var_72);
                    var_73 = wp::extract(var_74, var_42);
                    var_75 = 1e-09;
                    var_76 = wp::add(var_73, var_75);
                    var_77 = wp::sub(var_71, var_76);
                    var_78 = wp::abs(var_77);
                    var_79 = 1e-12;
                    var_80 = (var_78 < var_79);
                    var_60 = var_60 || var_80;
                }
                if (var_60) {
                    // wp.atomic_max(ambiguous,0,1)                                               <L 79>
                    var_83 = wp::atomic_max(var_ambiguous, var_81, var_82);
                }
                // if p[k]<low[i][k]-wp.float64(1.e-9) or p[k]>high[i][k]+wp.float64(1.e-9):matched=False       <L 77>
                var_86 = wp::extract(var_7, var_84);
                var_87 = wp::address(var_low, var_40);
                var_89 = wp::load(var_87);
                var_88 = wp::extract(var_89, var_84);
                var_90 = 1e-09;
                var_91 = wp::sub(var_88, var_90);
                var_92 = (var_86 < var_91);
                var_85 = var_92;
                if (!var_85) {
                    var_93 = wp::extract(var_7, var_84);
                    var_94 = wp::address(var_high, var_40);
                    var_96 = wp::load(var_94);
                    var_95 = wp::extract(var_96, var_84);
                    var_97 = 1e-09;
                    var_98 = wp::add(var_95, var_97);
                    var_99 = (var_93 > var_98);
                    var_85 = var_85 || var_99;
                }
                if (var_85) {
                }
                var_101 = wp::where(var_85, var_100, var_59);
                // if wp.abs(p[k]-(low[i][k]-wp.float64(1.e-9)))<wp.float64(1.e-12) or wp.abs(p[k]-(high[i][k]+wp.float64(1.e-9)))<wp.float64(1.e-12):       <L 78>
                var_103 = wp::extract(var_7, var_84);
                var_104 = wp::address(var_low, var_40);
                var_106 = wp::load(var_104);
                var_105 = wp::extract(var_106, var_84);
                var_107 = 1e-09;
                var_108 = wp::sub(var_105, var_107);
                var_109 = wp::sub(var_103, var_108);
                var_110 = wp::abs(var_109);
                var_111 = 1e-12;
                var_112 = (var_110 < var_111);
                var_102 = var_112;
                if (!var_102) {
                    var_113 = wp::extract(var_7, var_84);
                    var_114 = wp::address(var_high, var_40);
                    var_116 = wp::load(var_114);
                    var_115 = wp::extract(var_116, var_84);
                    var_117 = 1e-09;
                    var_118 = wp::add(var_115, var_117);
                    var_119 = wp::sub(var_113, var_118);
                    var_120 = wp::abs(var_119);
                    var_121 = 1e-12;
                    var_122 = (var_120 < var_121);
                    var_102 = var_102 || var_122;
                }
                if (var_102) {
                    // wp.atomic_max(ambiguous,0,1)                                               <L 79>
                    var_125 = wp::atomic_max(var_ambiguous, var_123, var_124);
                }
                // if p[k]<low[i][k]-wp.float64(1.e-9) or p[k]>high[i][k]+wp.float64(1.e-9):matched=False       <L 77>
                var_128 = wp::extract(var_7, var_126);
                var_129 = wp::address(var_low, var_40);
                var_131 = wp::load(var_129);
                var_130 = wp::extract(var_131, var_126);
                var_132 = 1e-09;
                var_133 = wp::sub(var_130, var_132);
                var_134 = (var_128 < var_133);
                var_127 = var_134;
                if (!var_127) {
                    var_135 = wp::extract(var_7, var_126);
                    var_136 = wp::address(var_high, var_40);
                    var_138 = wp::load(var_136);
                    var_137 = wp::extract(var_138, var_126);
                    var_139 = 1e-09;
                    var_140 = wp::add(var_137, var_139);
                    var_141 = (var_135 > var_140);
                    var_127 = var_127 || var_141;
                }
                if (var_127) {
                }
                var_143 = wp::where(var_127, var_142, var_101);
                // if wp.abs(p[k]-(low[i][k]-wp.float64(1.e-9)))<wp.float64(1.e-12) or wp.abs(p[k]-(high[i][k]+wp.float64(1.e-9)))<wp.float64(1.e-12):       <L 78>
                var_145 = wp::extract(var_7, var_126);
                var_146 = wp::address(var_low, var_40);
                var_148 = wp::load(var_146);
                var_147 = wp::extract(var_148, var_126);
                var_149 = 1e-09;
                var_150 = wp::sub(var_147, var_149);
                var_151 = wp::sub(var_145, var_150);
                var_152 = wp::abs(var_151);
                var_153 = 1e-12;
                var_154 = (var_152 < var_153);
                var_144 = var_154;
                if (!var_144) {
                    var_155 = wp::extract(var_7, var_126);
                    var_156 = wp::address(var_high, var_40);
                    var_158 = wp::load(var_156);
                    var_157 = wp::extract(var_158, var_126);
                    var_159 = 1e-09;
                    var_160 = wp::add(var_157, var_159);
                    var_161 = wp::sub(var_155, var_160);
                    var_162 = wp::abs(var_161);
                    var_163 = 1e-12;
                    var_164 = (var_162 < var_163);
                    var_144 = var_144 || var_164;
                }
                if (var_144) {
                    // wp.atomic_max(ambiguous,0,1)                                               <L 79>
                    var_167 = wp::atomic_max(var_ambiguous, var_165, var_166);
                }
                // delta=wp.length(c-colors[i])                                                   <L 80>
                var_168 = wp::address(var_colors, var_40);
                var_170 = wp::load(var_168);
                var_169 = wp::sub(var_32, var_170);
                var_171 = wp::length(var_169);
                // if not finite(low[i]) or not finite(high[i]) or not finite(colors[i]):matched=False       <L 81>
                var_173 = wp::address(var_low, var_40);
                var_175 = wp::load(var_173);
                var_174 = finite_0(var_175);
                var_176 = wp::unot(var_174);
                var_172 = var_176;
                if (!var_172) {
                    var_177 = wp::address(var_high, var_40);
                    var_179 = wp::load(var_177);
                    var_178 = finite_0(var_179);
                    var_180 = wp::unot(var_178);
                    var_172 = var_172 || var_180;
                }
                if (!var_172) {
                    var_181 = wp::address(var_colors, var_40);
                    var_183 = wp::load(var_181);
                    var_182 = finite_0(var_183);
                    var_184 = wp::unot(var_182);
                    var_172 = var_172 || var_184;
                }
                if (var_172) {
                }
                var_186 = wp::where(var_172, var_185, var_143);
                // if delta>color_tol:matched=False                                               <L 82>
                var_187 = (var_171 > var_color_tol);
                if (var_187) {
                }
                var_189 = wp::where(var_187, var_188, var_186);
                // if wp.abs(delta-color_tol)<wp.float64(1.e-12):wp.atomic_max(ambiguous,0,1)       <L 83>
                var_190 = wp::sub(var_171, var_color_tol);
                var_191 = wp::abs(var_190);
                var_192 = 1e-12;
                var_193 = (var_191 < var_192);
                if (var_193) {
                    var_196 = wp::atomic_max(var_ambiguous, var_194, var_195);
                }
                // if matched:                                                                    <L 84>
                if (var_189) {
                    // if label!=-1:label=-2                                                      <L 85>
                    var_198 = (var_34 != var_197);
                    if (var_198) {
                    }
                    var_200 = wp::where(var_198, var_199, var_34);
                    if (!var_198) {
                        // else:label=i+1                                                         <L 86>
                        var_202 = wp::add(var_40, var_201);
                    }
                    var_203 = wp::where(var_198, var_200, var_202);
                }
                var_204 = wp::where(var_189, var_203, var_34);
                wp::assign(var_34, var_204);
                goto start_for_0;
            end_for_0:;
            // projected=p-wp.dot(p-center,normal)*normal;relative=projected-origin               <L 87>
            var_205 = wp::sub(var_7, var_center);
            var_206 = wp::dot(var_205, var_normal);
            var_207 = wp::mul(var_206, var_normal);
            var_208 = wp::sub(var_7, var_207);
            var_209 = wp::sub(var_208, var_origin);
            // coords=wp.vec2d(wp.dot(relative,u),wp.dot(relative,v));inside=finite(projected) and wp.abs(wp.dot(relative,normal))<=wp.float64(1.e-7)       <L 88>
            var_210 = wp::dot(var_209, var_u);
            var_211 = wp::dot(var_209, var_v);
            var_212 = wp::vec_t<2, wp::float64>(var_210, var_211);
            var_214 = finite_0(var_208);
            var_213 = var_214;
            if (var_213) {
                var_215 = wp::dot(var_209, var_normal);
                var_216 = wp::abs(var_215);
                var_217 = 1e-07;
                var_218 = (var_216 <= var_217);
                var_213 = var_213 && var_218;
            }
            // for i in range(polygon.shape[0]):                                                  <L 89>
            var_219 = &(var_polygon.shape);
            var_222 = wp::load(var_219);
            var_221 = wp::extract(var_222, var_220);
            var_223 = wp::range(var_221);
            start_for_2:;
                if (iter_cmp(var_223) == 0) goto end_for_2;
                var_224 = wp::iter_next(var_223);
                // offset=coords-polygon[i];side=edges[i][0]*offset[1]-edges[i][1]*offset[0]       <L 90>
                var_225 = wp::address(var_polygon, var_224);
                var_227 = wp::load(var_225);
                var_226 = wp::sub(var_212, var_227);
                var_228 = wp::address(var_edges, var_224);
                var_231 = wp::load(var_228);
                var_230 = wp::extract(var_231, var_229);
                var_233 = wp::extract(var_226, var_232);
                var_234 = wp::mul(var_230, var_233);
                var_235 = wp::address(var_edges, var_224);
                var_238 = wp::load(var_235);
                var_237 = wp::extract(var_238, var_236);
                var_240 = wp::extract(var_226, var_239);
                var_241 = wp::mul(var_237, var_240);
                var_242 = wp::sub(var_234, var_241);
                // if side<wp.float64(-1.e-14):inside=False                                       <L 91>
                var_243 = -1e-14;
                var_244 = (var_242 < var_243);
                if (var_244) {
                }
                var_246 = wp::where(var_244, var_245, var_213);
                // if wp.abs(side+wp.float64(1.e-14))<wp.float64(1.e-15):wp.atomic_max(ambiguous,0,1)       <L 92>
                var_247 = 1e-14;
                var_248 = wp::add(var_242, var_247);
                var_249 = wp::abs(var_248);
                var_250 = 1e-15;
                var_251 = (var_249 < var_250);
                if (var_251) {
                    var_254 = wp::atomic_max(var_ambiguous, var_252, var_253);
                }
                wp::assign(var_213, var_246);
                goto start_for_2;
            end_for_2:;
            // if inside:                                                                         <L 93>
            if (var_213) {
                // xx=wp.min(wp.max(coords[0],wp.float64(0.)),upper[0]);yy=wp.min(wp.max(coords[1],wp.float64(0.)),upper[1])       <L 94>
                var_256 = wp::extract(var_212, var_255);
                var_257 = 0.0;
                var_258 = wp::max(var_256, var_257);
                var_260 = wp::extract(var_upper, var_259);
                var_261 = wp::min(var_258, var_260);
                var_263 = wp::extract(var_212, var_262);
                var_264 = 0.0;
                var_265 = wp::max(var_263, var_264);
                var_267 = wp::extract(var_upper, var_266);
                var_268 = wp::min(var_265, var_267);
                // if wp.abs(xx/resolution-wp.round(xx/resolution))<wp.float64(1.e-10) or wp.abs(yy/resolution-wp.round(yy/resolution))<wp.float64(1.e-10):wp.atomic_max(ambiguous,0,1)       <L 95>
                var_270 = wp::div(var_261, var_resolution);
                var_271 = wp::div(var_261, var_resolution);
                var_272 = wp::round(var_271);
                var_273 = wp::sub(var_270, var_272);
                var_274 = wp::abs(var_273);
                var_275 = 1e-10;
                var_276 = (var_274 < var_275);
                var_269 = var_276;
                if (!var_269) {
                    var_277 = wp::div(var_268, var_resolution);
                    var_278 = wp::div(var_268, var_resolution);
                    var_279 = wp::round(var_278);
                    var_280 = wp::sub(var_277, var_279);
                    var_281 = wp::abs(var_280);
                    var_282 = 1e-10;
                    var_283 = (var_281 < var_282);
                    var_269 = var_269 || var_283;
                }
                if (var_269) {
                    var_286 = wp::atomic_max(var_ambiguous, var_284, var_285);
                }
                // ix=wp.min(int(wp.floor(xx/resolution)),lookup.shape[1]-1);iy=wp.min(int(wp.floor(yy/resolution)),lookup.shape[0]-1)       <L 96>
                var_287 = wp::div(var_261, var_resolution);
                var_288 = wp::floor(var_287);
                var_289 = wp::int(var_288);
                var_290 = &(var_lookup.shape);
                var_293 = wp::load(var_290);
                var_292 = wp::extract(var_293, var_291);
                var_295 = wp::sub(var_292, var_294);
                var_296 = wp::min(var_289, var_295);
                var_297 = wp::div(var_268, var_resolution);
                var_298 = wp::floor(var_297);
                var_299 = wp::int(var_298);
                var_300 = &(var_lookup.shape);
                var_303 = wp::load(var_300);
                var_302 = wp::extract(var_303, var_301);
                var_305 = wp::sub(var_302, var_304);
                var_306 = wp::min(var_299, var_305);
                // index=lookup[iy,ix]                                                            <L 97>
                var_307 = wp::address(var_lookup, var_306, var_296);
                var_309 = wp::load(var_307);
                var_308 = wp::copy(var_309);
                // if index>=0 and index<result.shape[0]:                                         <L 98>
                var_312 = (var_308 >= var_311);
                var_310 = var_312;
                if (var_310) {
                    var_313 = &(var_result.shape);
                    var_316 = wp::load(var_313);
                    var_315 = wp::extract(var_316, var_314);
                    var_317 = (var_308 < var_315);
                    var_310 = var_310 && var_317;
                }
                if (var_310) {
                    // desired=wp.int32(-1)                                                       <L 99>
                    var_319 = wp::int32(var_318);
                    // if label>0:desired=label                                                   <L 100>
                    var_321 = (var_34 > var_320);
                    if (var_321) {
                        var_322 = wp::copy(var_34);
                    }
                    var_323 = wp::where(var_321, var_322, var_319);
                    // old=wp.atomic_cas(result,int(index),0,desired)                             <L 101>
                    var_324 = wp::int(var_308);
                    var_326 = wp::atomic_cas(var_result, var_324, var_325, var_323);
                    // if old!=0 and old!=desired:wp.atomic_exch(result,int(index),-1)            <L 102>
                    var_329 = (var_326 != var_328);
                    var_327 = var_329;
                    if (var_327) {
                        var_330 = (var_326 != var_323);
                        var_327 = var_327 && var_330;
                    }
                    if (var_327) {
                        var_331 = wp::int(var_308);
                        var_333 = wp::atomic_exch(var_result, var_331, var_332);
                    }
                }
            }
        }
    }
}



extern "C" __global__ void pixels_cfdf7af6_cuda_kernel_forward(
    wp::launch_bounds_t<2> dim,
    wp::array_t<wp::vec_t<3, wp::float64>> var_cloud,
    wp::array_t<wp::vec_t<3, wp::float64>> var_rgb,
    wp::array_t<wp::int32> var_background,
    wp::vec_t<3, wp::float64> var_eye,
    wp::mat_t<3, 3, wp::float64> var_rotation,
    wp::vec_t<3, wp::float64> var_origin,
    wp::vec_t<3, wp::float64> var_normal,
    wp::vec_t<3, wp::float64> var_color,
    wp::float64 var_color_tol,
    wp::float64 var_plane_tol,
    wp::array_t<wp::int64> var_support,
    wp::array_t<wp::int32> var_object_mask,
    wp::array_t<wp::int32> var_ambiguous)
{
    wp::tile_shared_storage_t tile_mem;

    for (size_t _idx = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) + static_cast<size_t>(threadIdx.x);
         _idx < dim.size;
         _idx += static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x))
    {
            // reset shared memory allocator
        wp::tile_shared_storage_t::init();

        //---------
        // primal vars
        wp::int32 var_0;
        wp::int32 var_1;
        wp::vec_t<3, wp::float64>* var_2;
        wp::vec_t<3, wp::float64> var_3;
        wp::vec_t<3, wp::float64> var_4;
        wp::vec_t<3, wp::float64>* var_5;
        wp::vec_t<3, wp::float64> var_6;
        wp::vec_t<3, wp::float64> var_7;
        const wp::int32 var_8 = 0;
        wp::float64 var_9;
        const wp::int32 var_10 = 1;
        wp::float64 var_11;
        const wp::int32 var_12 = 2;
        wp::float64 var_13;
        wp::float64 var_14;
        wp::float64 var_15;
        wp::float64 var_16;
        wp::float64 var_17;
        wp::vec_t<3, wp::float64> var_18;
        wp::vec_t<3, wp::float64> var_19;
        wp::float64 var_20;
        bool var_21;
        wp::float64 var_22;
        bool var_23;
        bool var_24;
        bool var_25;
        bool var_26;
        wp::int32* var_27;
        const wp::int32 var_28 = 0;
        bool var_29;
        wp::int32 var_30;
        wp::mat_t<3, 3, wp::float64> var_31;
        wp::vec_t<3, wp::float64> var_32;
        wp::vec_t<3, wp::float64> var_33;
        const wp::int32 var_34 = 2;
        wp::float64 var_35;
        wp::float64 var_36;
        bool var_37;
        wp::vec_t<3, wp::float64> var_38;
        wp::float64 var_39;
        wp::int64 var_40;
        bool var_41;
        wp::float64 var_42;
        bool var_43;
        wp::int64 var_44;
        const wp::int32 var_45 = 0;
        wp::int32 var_46;
        bool var_47;
        bool var_48;
        bool var_49;
        const wp::int32 var_50 = 1;
        wp::int32 var_51;
        bool var_52;
        bool var_53;
        wp::float64 var_54;
        wp::float64 var_55;
        wp::float64 var_56;
        wp::float64 var_57;
        bool var_58;
        wp::float64 var_59;
        wp::float64 var_60;
        wp::float64 var_61;
        bool var_62;
        const wp::int32 var_63 = 0;
        const wp::int32 var_64 = 1;
        wp::int32 var_65;
        //---------
        // forward
        // def pixels(cloud:wp.array2d(dtype=wp.vec3d),rgb:wp.array2d(dtype=wp.vec3d),background:wp.array2d(dtype=wp.int32),       <L 14>
        // y,x=wp.tid();p=cloud[y,x];c=rgb[y,x]                                                   <L 18>
        builtin_tid2d(var_0, var_1);
        var_2 = wp::address(var_cloud, var_0, var_1);
        var_4 = wp::load(var_2);
        var_3 = wp::copy(var_4);
        var_5 = wp::address(var_rgb, var_0, var_1);
        var_7 = wp::load(var_5);
        var_6 = wp::copy(var_7);
        // peak=wp.max(c[0],wp.max(c[1],c[2]));delta=wp.length(c/wp.max(peak,wp.float64(1.))-color)       <L 19>
        var_9 = wp::extract(var_6, var_8);
        var_11 = wp::extract(var_6, var_10);
        var_13 = wp::extract(var_6, var_12);
        var_14 = wp::max(var_11, var_13);
        var_15 = wp::max(var_9, var_14);
        var_16 = 1.0;
        var_17 = wp::max(var_15, var_16);
        var_18 = wp::div(var_6, var_17);
        var_19 = wp::sub(var_18, var_color);
        var_20 = wp::length(var_19);
        // platform=peak>=wp.float64(8.) and delta<=color_tol                                     <L 20>
        var_22 = 8.0;
        var_23 = (var_15 >= var_22);
        var_21 = var_23;
        if (var_21) {
            var_24 = (var_20 <= var_color_tol);
            var_21 = var_21 && var_24;
        }
        // valid=finite(p) and background[y,x]==0 and (wp.transpose(rotation)*(p-eye))[2]<wp.float64(0.)       <L 21>
        var_26 = finite_0(var_3);
        var_25 = var_26;
        if (var_25) {
            var_27 = wp::address(var_background, var_0, var_1);
            var_30 = wp::load(var_27);
            var_29 = (var_30 == var_28);
            var_25 = var_25 && var_29;
        }
        if (var_25) {
            var_31 = wp::transpose(var_rotation);
            var_32 = wp::sub(var_3, var_eye);
            var_33 = wp::mul(var_31, var_32);
            var_35 = wp::extract(var_33, var_34);
            var_36 = 0.0;
            var_37 = (var_35 < var_36);
            var_25 = var_25 && var_37;
        }
        // signed=wp.dot(p-origin,normal)                                                         <L 22>
        var_38 = wp::sub(var_3, var_origin);
        var_39 = wp::dot(var_38, var_normal);
        // support[y,x]=wp.int64(1)                                                               <L 23>
        var_40 = 1ll;
        wp::array_store(var_support, var_0, var_1, var_40);
        // if valid and platform and wp.abs(signed)<=plane_tol:support[y,x]=wp.int64(0)           <L 24>
        var_41 = var_25;
        if (var_41) {
            var_41 = var_41 && var_21;
        }
        if (var_41) {
            var_42 = wp::abs(var_39);
            var_43 = (var_42 <= var_plane_tol);
            var_41 = var_41 && var_43;
        }
        if (var_41) {
            var_44 = 0ll;
            wp::array_store(var_support, var_0, var_1, var_44);
        }
        // object_mask[y,x]=wp.int32(0)                                                           <L 25>
        var_46 = wp::int32(var_45);
        wp::array_store(var_object_mask, var_0, var_1, var_46);
        // if valid and not platform and signed>plane_tol:object_mask[y,x]=wp.int32(1)            <L 26>
        var_47 = var_25;
        if (var_47) {
            var_48 = wp::unot(var_21);
            var_47 = var_47 && var_48;
        }
        if (var_47) {
            var_49 = (var_39 > var_plane_tol);
            var_47 = var_47 && var_49;
        }
        if (var_47) {
            var_51 = wp::int32(var_50);
            wp::array_store(var_object_mask, var_0, var_1, var_51);
        }
        // if valid and (wp.abs(wp.abs(signed)-plane_tol)<wp.float64(1.e-12) or wp.abs(delta-color_tol)<wp.float64(1.e-12)):       <L 27>
        var_52 = var_25;
        if (var_52) {
            var_54 = wp::abs(var_39);
            var_55 = wp::sub(var_54, var_plane_tol);
            var_56 = wp::abs(var_55);
            var_57 = 1e-12;
            var_58 = (var_56 < var_57);
            var_53 = var_58;
            if (!var_53) {
                var_59 = wp::sub(var_20, var_color_tol);
                var_60 = wp::abs(var_59);
                var_61 = 1e-12;
                var_62 = (var_60 < var_61);
                var_53 = var_53 || var_62;
            }
            var_52 = var_52 && var_53;
        }
        if (var_52) {
            // wp.atomic_max(ambiguous,0,1)                                                       <L 28>
            var_65 = wp::atomic_max(var_ambiguous, var_63, var_64);
        }
    }
}



extern "C" __global__ void merge_bf7d0413_cuda_kernel_forward(
    wp::launch_bounds_t<1> dim,
    wp::array_t<wp::int32> var_occupied,
    wp::array_t<wp::int32> var_result)
{
    wp::tile_shared_storage_t tile_mem;

    for (size_t _idx = static_cast<size_t>(blockDim.x) * static_cast<size_t>(blockIdx.x) + static_cast<size_t>(threadIdx.x);
         _idx < dim.size;
         _idx += static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x))
    {
            // reset shared memory allocator
        wp::tile_shared_storage_t::init();

        //---------
        // primal vars
        wp::int32 var_0;
        wp::int32* var_1;
        const wp::int32 var_2 = 0;
        bool var_3;
        wp::int32 var_4;
        wp::int32* var_5;
        wp::int32 var_6;
        //---------
        // forward
        // def merge(occupied:wp.array(dtype=wp.int32),result:wp.array(dtype=wp.int32)):          <L 105>
        // i=wp.tid()                                                                             <L 106>
        var_0 = builtin_tid1d();
        // if occupied[i]!=0:result[i]=occupied[i]                                                <L 107>
        var_1 = wp::address(var_occupied, var_0);
        var_4 = wp::load(var_1);
        var_3 = (var_4 != var_2);
        if (var_3) {
            var_5 = wp::address(var_occupied, var_0);
            var_6 = wp::load(var_5);
            wp::array_store(var_result, var_0, var_6);
        }
    }
}

