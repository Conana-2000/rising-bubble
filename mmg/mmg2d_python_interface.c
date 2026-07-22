#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mmg/mmg2d/libmmg2d.h"

/* Function declaration to be used by Python */
void free_mmg_arrays(
    double *vertices,
    int *edges,
    int *edge_references,
    int *triangles,
    int *triangle_references
);

int mmg2d_process(
    int numVertices,
    double *vertices,
    int numElements,
    int *elements,
    int num_boundary_edges,
    int *boundary_edges,
    double *levelSetValues,
    int *pNewNumVertices,
    double **pNewVertices,
    int *pNewNumEdges,
    int **pNewEdges,
    int **pNewRefEdges,
    int *pNewNumElements,
    int **pNewElements,
    int **pNewRefElements,
    double rmc,
    double hmin,
    double hmax,
    double hgrad,
    double hausd,
    int verbose
);


/* Function to free the allocated arrays */
void free_mmg_arrays(
    double *vertices,
    int *edges,
    int *edge_references,
    int *triangles,
    int *triangle_references
) {
    if (vertices != NULL) {
        free(vertices);
    }
    if (edges != NULL) {
        free(edges);
    }
    if (edge_references != NULL) {
        free(edge_references);
    }
    if (triangles != NULL) {
        free(triangles);
    }
    if (triangle_references != NULL) {
        free(triangle_references);
    }
}

/*
1-based indexing for the connectivity array!
*/
int mmg2d_process(
    int numVertices,
    double *vertices,
    int numElements,
    int *elements,
    int num_boundary_edges,
    int *boundary_edges,
    double *levelSetValues,
    int *pNewNumVertices,
    double **pNewVertices,
    int *pNewNumEdges,
    int **pNewEdges,
    int **pNewRefEdges,
    int *pNewNumElements,
    int **pNewElements,
    int **pNewRefElements,
    double rmc,
    double hmin,
    double hmax,
    double hgrad,
    double hausd,
    int verbose
) {
    MMG5_pMesh mmgMesh = NULL;
    MMG5_pSol  mmgLs   = NULL;
    MMG5_int   np, k;
    int        ier;

      
    /* Initialize mesh and sol structures */
    MMG2D_Init_mesh(MMG5_ARG_start,
        MMG5_ARG_ppMesh, &mmgMesh, MMG5_ARG_ppLs, &mmgLs,
        MMG5_ARG_end);
    if ( MMG2D_Set_iparameter(mmgMesh, NULL, MMG2D_IPARAM_iso, 1) != 1 )
        return EXIT_FAILURE;

    /* Build the mesh from coordinates and connectivity */
    if ( MMG2D_Set_meshSize(mmgMesh, numVertices, numElements, 0, num_boundary_edges) != 1 )
        return EXIT_FAILURE;
    if ( MMG2D_Set_vertices(mmgMesh, vertices, NULL) != 1 )
        return EXIT_FAILURE;
    if ( MMG2D_Set_triangles(mmgMesh, elements, NULL) != 1 )
        return EXIT_FAILURE;
        
    
    if ( num_boundary_edges > 0 ) {
        if ( MMG2D_Set_edges(mmgMesh, boundary_edges, NULL) != 1 ) {
        return EXIT_FAILURE;
        }
    }
    
 
    /* Adding the level-set function */
    if ( MMG2D_Set_solSize(mmgMesh, mmgLs, MMG5_Vertex, numVertices, MMG5_Scalar) != 1)
        return EXIT_FAILURE;
    if ( MMG2D_Set_scalarSols(mmgLs, levelSetValues) != 1 )
        return EXIT_FAILURE;

   
    /* (not mandatory): check if the number of given entities match with mesh size */
    if ( MMG2D_Chk_meshData(mmgMesh,mmgLs) != 1 ) return EXIT_FAILURE;
    
    /* (not mandatory): set your global parameters using the
         MMG2D_Set_iparameter and MMG2D_Set_dparameter function
        (resp. for integer parameters and double param)*/
    
    if(hmin==hmax) hmin*=0.9999; //We dont want to have a warning if we set both parameters to the same value
    MMG2D_Set_dparameter(mmgMesh, NULL, MMG2D_DPARAM_hmax, hmax);
    MMG2D_Set_dparameter(mmgMesh, NULL, MMG2D_DPARAM_hmin, hmin);
    MMG2D_Set_dparameter(mmgMesh, NULL, MMG2D_DPARAM_rmc, rmc);
    MMG2D_Set_dparameter(mmgMesh, NULL, MMG2D_DPARAM_hgrad, hgrad);
    MMG2D_Set_iparameter(mmgMesh, NULL, MMG2D_IPARAM_verbose, verbose);

    MMG2D_Set_iparameter(mmgMesh, NULL, MMG2D_IPARAM_numberOfLocalParam, 10);
    
    for(int i=1;i<11;i++){
        MMG2D_Set_localParameter(mmgMesh,NULL,MMG5_Edg,i,hmin,hmin,hausd);       
    }
    

    

    /* isovalue discretization: as we don't want to impose an input metric we
     * pass NULL instead of the metric structure as function argument */
    ier = MMG2D_mmg2dls(mmgMesh, mmgLs, NULL);
    
    if ( ier != MMG5_SUCCESS ) {
        fprintf(stderr, "MMG2DLS failed with code: %d\n", ier);
        return ier;
    }

   
    /** Get connectivity and coordinates */
    int new_numVertices, new_numTriangles, new_numEdges;
    if ( MMG2D_Get_meshSize(mmgMesh, &new_numVertices, &new_numTriangles, NULL, &new_numEdges) != 1 ) {
        return EXIT_FAILURE;
    }
    double *new_vertices = malloc(new_numVertices * 2 * sizeof(double));
    int *new_edges = malloc(new_numEdges * 2 * sizeof(int));
    int *new_edge_references = malloc(new_numEdges * sizeof(int));
    int *new_triangles = malloc(new_numTriangles * 3 * sizeof(int));
    int *new_triangle_references = malloc(new_numTriangles * sizeof(int));
    if ( MMG2D_Get_vertices(mmgMesh, new_vertices, NULL, NULL, NULL) != 1 ) {
        return EXIT_FAILURE;
    }
    if ( MMG2D_Get_edges(mmgMesh, new_edges, new_edge_references, NULL, NULL) != 1 ) {
        return EXIT_FAILURE;
    }
    if ( MMG2D_Get_triangles(mmgMesh, new_triangles, new_triangle_references, NULL) != 1 ) {
        return EXIT_FAILURE;
    }

    *pNewNumVertices = new_numVertices;
    *pNewVertices = new_vertices;
    *pNewNumEdges = new_numEdges;
    *pNewEdges = new_edges;
    *pNewRefEdges = new_edge_references;
    *pNewNumElements = new_numTriangles;
    *pNewElements = new_triangles;
    *pNewRefElements = new_triangle_references;
    /* free the MMG2D5 structures */
    MMG2D_Free_all(MMG5_ARG_start,
                    MMG5_ARG_ppMesh, &mmgMesh, MMG5_ARG_ppLs, &mmgLs,
                    MMG5_ARG_end);
    /* The remaining arrays must be freed with the corresponding function
     * through python after copying to numpy arrays */
    return MMG5_SUCCESS;
}
