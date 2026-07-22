#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mmg/mmg3d/libmmg3d.h"

/* Function declaration to be used by Python */
void free_mmg_arrays(
    double *vertices,
    int *facets,
    int *facet_references,
    int *elements,
    int *element_references
);

int mmg3d_process(
    int numVertices,
    double *vertices,
    int numElements,
    int *elements,
    int num_boundary_facets,
    int *boundary_facets,
    double *levelSetValues,
    int *pNewNumVertices,
    double **pNewVertices,
    int *pNewNumFacets,
    int **pNewFacets,
    int **pNewRefFacets,
    int *pNewNumElements,
    int **pNewElements,
    int **pNewRefElements,
    double rmc,
    //int numCorners,
    //int *corners,
    int numRidges,
    int *ridges,
    double hmin,
    double hmax,
    double hgrad,
    double haus,
    int angle,
    int verbose
);


/* Function to free the allocated arrays */
void free_mmg_arrays(
    double *vertices,
    int *facets,
    int *facet_references,
    int *elements,
    int *element_references
) {
    if (vertices != NULL) {
        free(vertices);
    }
    if (facets != NULL) {
        free(facets);
    }
    if (facet_references != NULL) {
        free(facet_references);
    }
    if (elements != NULL) {
        free(elements);
    }
    if (element_references != NULL) {
        free(element_references);
    }
}

/*
1-based indexing for the connectivity array!
*/
int mmg3d_process(
    int numVertices,
    double *vertices,
    int numElements,
    int *elements,
    int num_boundary_facets,
    int *boundary_facets,
    double *levelSetValues,
    int *pNewNumVertices,
    double **pNewVertices,
    int *pNewNumFacets,
    int **pNewFacets,
    int **pNewRefFacets,
    int *pNewNumElements,
    int **pNewElements,
    int **pNewRefElements,
    double rmc,
    //int numCorners,
    //int *corners,
    int numRidges,
    int *ridges,
    double hmin,
    double hmax,
    double hgrad,
    double hausd,
    int angle,
    int verbose
) {
    MMG5_pMesh mmgMesh = NULL;
    MMG5_pSol  mmgLs   = NULL;
    MMG5_int   np, k;
    int        ier;

    /* Initialize mesh and sol structures */
    MMG3D_Init_mesh(MMG5_ARG_start,
        MMG5_ARG_ppMesh, &mmgMesh, MMG5_ARG_ppLs, &mmgLs,
        MMG5_ARG_end);
    if ( MMG3D_Set_iparameter(mmgMesh, NULL, MMG3D_IPARAM_iso, 1) != 1 )
        return EXIT_FAILURE;
    
    /* Build the mesh from coordinates and connectivity */
    if ( MMG3D_Set_meshSize(mmgMesh, numVertices, numElements, 0, num_boundary_facets, 0, numRidges) != 1 )
        return EXIT_FAILURE;
    if ( MMG3D_Set_vertices(mmgMesh, vertices, NULL) != 1 )
        return EXIT_FAILURE;
    if ( MMG3D_Set_tetrahedra(mmgMesh, elements, NULL) != 1 )
        return EXIT_FAILURE;
    
    
    if (num_boundary_facets > 0){
        if ( MMG3D_Set_triangles(mmgMesh, boundary_facets, NULL) !=1 ){
            return EXIT_FAILURE;
        }
    }
    
    /*
    // Set corners
    for (int i = 0; i < numCorners; i++) {
        MMG3D_Set_corner(mmgMesh, corners[i]);
    }
    */


    MMG3D_Set_edges(mmgMesh, ridges, NULL);
    
    // Set ridges
    for (int i=0; i < numRidges; i++) {
        MMG3D_Set_ridge(mmgMesh, i+1);
    }
    
    /* Adding the level-set function */
    if ( MMG3D_Set_solSize(mmgMesh, mmgLs, MMG5_Vertex, numVertices, MMG5_Scalar) != 1)
        return EXIT_FAILURE;
    if ( MMG3D_Set_scalarSols(mmgLs, levelSetValues) != 1 )
        return EXIT_FAILURE;

    
    /* (not mandatory): check if the number of given entities match with mesh size */
    if ( MMG3D_Chk_meshData(mmgMesh,mmgLs) != 1 ) return EXIT_FAILURE;

    
    if(hmin==hmax) hmin*=0.9999; //We dont want to have a warning if we set both parameters to the same value
    // Removal of parasitic components
    MMG3D_Set_dparameter(mmgMesh, NULL, MMG3D_DPARAM_rmc, rmc);
    // Gradation value (how quick we can get from hmin to hmax)
    MMG3D_Set_dparameter(mmgMesh, NULL, MMG3D_DPARAM_hgrad, hgrad);
    MMG3D_Set_dparameter(mmgMesh, NULL, MMG3D_DPARAM_hmin, hmin);
    MMG3D_Set_dparameter(mmgMesh, NULL, MMG3D_DPARAM_hmax, hmax);
    MMG3D_Set_iparameter(mmgMesh, NULL, MMG3D_IPARAM_verbose, verbose);

    // LS function is smooth, thus we don't want to detect ridges:
    MMG3D_Set_iparameter(mmgMesh, NULL, MMG3D_IPARAM_angle, angle);

    MMG3D_Set_iparameter(mmgMesh, NULL, MMG3D_IPARAM_numberOfLocalParam, 13);

    for(int i=1;i<14;i++){
        MMG3D_Set_localParameter(mmgMesh,NULL,MMG5_Triangle,i,hmin,hmin,hausd);       
    }
    /* isovalue discretization: as we don't want to impose an input metric we
     * pass NULL instead of the metric structure as function argument */
    ier = MMG3D_mmg3dls(mmgMesh, mmgLs, NULL);
    if ( ier != MMG5_SUCCESS ) {
        fprintf(stderr, "MMG3DLS failed with code: %d\n", ier);
        return ier;
    }

    /** Get connectivity and coordinates */
    int new_numVertices, new_numElements, new_numFacets;
    if ( MMG3D_Get_meshSize(mmgMesh, &new_numVertices, &new_numElements, NULL, &new_numFacets, NULL, NULL) != 1 ) {
        return EXIT_FAILURE;
    }
    double *new_vertices = malloc(new_numVertices * 3 * sizeof(double));
    int *new_facets = malloc(new_numFacets * 3 * sizeof(int));
    int *new_facet_references = malloc(new_numFacets * sizeof(int));
    int *new_elements = malloc(new_numElements * 4 * sizeof(int));
    int *new_element_references = malloc(new_numElements * sizeof(int));
    if ( MMG3D_Get_vertices(mmgMesh, new_vertices, NULL, NULL, NULL) != 1 ) {
        return EXIT_FAILURE;
    }
    if ( MMG3D_Get_triangles(mmgMesh, new_facets, new_facet_references, NULL) != 1 ) {
        return EXIT_FAILURE;
    }
    if ( MMG3D_Get_tetrahedra(mmgMesh, new_elements, new_element_references, NULL) != 1 ) {
        return EXIT_FAILURE;
    }

    *pNewNumVertices = new_numVertices;
    *pNewVertices = new_vertices;
    *pNewNumFacets = new_numFacets;
    *pNewFacets = new_facets;
    *pNewRefFacets = new_facet_references;
    *pNewNumElements = new_numElements;
    *pNewElements = new_elements;
    *pNewRefElements = new_element_references;
    /* free the MMG2D5 structures */
    MMG3D_Free_all(MMG5_ARG_start,
                    MMG5_ARG_ppMesh, &mmgMesh, MMG5_ARG_ppLs, &mmgLs,
                    MMG5_ARG_end);
    /* The remaining arrays must be freed with the corresponding function
     * through python after copying to numpy arrays */
    return MMG5_SUCCESS;
}
