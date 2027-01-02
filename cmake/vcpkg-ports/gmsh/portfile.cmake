vcpkg_download_distfile(ARCHIVE
    URLS "https://gmsh.info/src/gmsh-${VERSION}-source.tgz"
    FILENAME "gmsh-${VERSION}-source.tgz"
    SHA512 33673d7f2655080b88dcf87a55fbaeab23470502225ef02a4fbee368d1e0a41dfe0107e22db904db4b0a1b756b3a6e555f4c192d719bd7937badc1c5f6149ebf
)
vcpkg_extract_source_archive(
    SOURCE_PATH
    ARCHIVE "${ARCHIVE}"
    PATCHES
        installdirs.diff
        linking-and-naming.diff
        isolate-eigen.diff
)

string(COMPARE EQUAL "${VCPKG_LIBRARY_LINKAGE}" "static" BUILD_LIB)
string(COMPARE EQUAL "${VCPKG_LIBRARY_LINKAGE}" "dynamic" BUILD_SHARED)
string(COMPARE EQUAL "${VCPKG_CRT_LINKAGE}" "static" STATIC_RUNTIME)

vcpkg_cmake_configure(
    SOURCE_PATH "${SOURCE_PATH}"
    DISABLE_PARALLEL_CONFIGURE
    OPTIONS
        -DENABLE_BUILD_LIB=${BUILD_LIB}
        -DENABLE_BUILD_SHARED=${BUILD_SHARED}
        -DENABLE_BUILD_DYNAMIC=OFF # Needs gfortran
        -DENABLE_MSVC_STATIC_RUNTIME=${STATIC_RUNTIME}
        -DGMSH_PACKAGER=vcpkg
        -DGMSH_RELEASE=ON
        -DENABLE_PACKAGE_STRIP=ON
        -DENABLE_SYSTEM_CONTRIB=OFF
        # Manually enable some features
        -DENABLE_MESH=ON
        -DENABLE_BLOSSOM=ON
        -DENABLE_EIGEN=ON
        -DENABLE_GMM=ON
        -DENABLE_OCTREE_SIZE_FIELD=ON
        -DENABLE_OPENMP=ON
        -DENABLE_OPTHOM=ON
        -DENABLE_SOLVER=ON
        -DENABLE_TINYOBJLOADER=ON
        # Not implement
        -DENABLE_BLAS_LAPACK=OFF
        -DENABLE_PROFILE=OFF
        -DENABLE_CGNS=OFF
        -DENABLE_CGNS_CPEX0045=OFF
        -DENABLE_FFMPEG=OFF
        -DENABLE_GRAPHICS=OFF # Requires mesh, post, plugins and onelab
        -DENABLE_HIERARCHICAL_BASIS=OFF
        -DENABLE_PARSER=OFF
        -DENABLE_PLUGINS=OFF
        -DENABLE_POST=OFF
        -DENABLE_POPPLER=OFF
        -DENABLE_PRIVATE_API=OFF
        -DENABLE_PRO=OFF
        -DENABLE_QUADMESHINGTOOLS=OFF
        -DENABLE_VISUDEV=OFF
        -DENABLE_WRAP_JAVA=OFF
        -DENABLE_WRAP_PYTHON=OFF
        # Optional features, disable by default
        -DENABLE_BOUNDARY_LAYERS=OFF
        -DENABLE_DISCRETECAD=OFF
        -DENABLE_DUAL_MESH=OFF
        -DENABLE_MATGMSH=OFF
        -DENABLE_MPI=OFF
        -DENABLE_NONCONFORMAL_REFINEMENT=OFF
        -DENABLE_OCC=OFF
        -DENABLE_OCC_CAF=OFF
        -DENABLE_OCC_STATIC=OFF
        -DENABLE_OCC_TBB=OFF
        -DENABLE_ZIPPER=OFF
        # Requires dependencies which not included in vcpkg yet
        -DENABLE_3M=OFF
        -DENABLE_BAMG=OFF
        -DENABLE_DOMHEX=OFF
        -DENABLE_FLTK=OFF # Needs executable fltk-config
        -DENABLE_GEOMETRYCENTRAL=OFF
        -DENABLE_GETDP=OFF
        -DENABLE_HXT=OFF
        -DENABLE_MATHEX=OFF
        -DENABLE_MED=OFF
        -DENABLE_MESQUITE=OFF
        -DENABLE_METIS=OFF
        -DENABLE_MTMETIS=OFF
        -DENABLE_MMG=OFF
        -DENABLE_MPEG_ENCODE=OFF
        -DENABLE_MUMPS=OFF
        -DENABLE_NETGEN=OFF
        -DENABLE_NII2MESH=OFF
        -DENABLE_NUMPY=OFF
        -DENABLE_PETSC4PY=OFF
        -DENABLE_ONELAB=OFF
        -DENABLE_OPENACC=OFF
        -DENABLE_PETSC=OFF
        -DENABLE_SLEPC=OFF
        -DENABLE_TCMALLOC=OFF
        -DENABLE_TINYXML2=OFF
        -DENABLE_VOROPP=OFF
        # experimental
        -DENABLE_BUILD_ANDROID=OFF
        -DENABLE_BUILD_IOS=OFF

        -DENABLE_OS_SPECIFIC_INSTALL=OFF # Needs system permission
        -DENABLE_RPATH=OFF # Should use dependencies in vcpkg
        -DENABLE_TESTS=OFF
        -DENABLE_GUI_TESTS=OFF
)

vcpkg_cmake_install()
vcpkg_cmake_config_fixup()

vcpkg_copy_tools(TOOL_NAMES gmsh AUTO_CLEAN)

file(REMOVE_RECURSE
    "${CURRENT_PACKAGES_DIR}/debug/include"
    "${CURRENT_PACKAGES_DIR}/debug/share"
)

file(INSTALL "${CMAKE_CURRENT_LIST_DIR}/usage" DESTINATION "${CURRENT_PACKAGES_DIR}/share/${PORT}")
vcpkg_install_copyright(FILE_LIST "${SOURCE_PATH}/LICENSE.txt")
