import numpy as np
import networkx as nx
import open3d as o3d
import os
import trimesh
import subprocess
from scipy.interpolate import splprep, splev
from scipy.spatial import cKDTree
from scipy.signal import savgol_filter
from scipy.spatial import Delaunay
from pymeshfix import MeshFix
from sklearn.cluster import DBSCAN
from collections import defaultdict
from shapely.geometry import Point, Polygon

folder_path = "/Users/anshshetty/Desktop/Enhatch Internship/development_files/bakpe"
folder = os.listdir(folder_path)
def o3d_to_trimesh(mesh):
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

def trimesh_to_o3d(mesh):
    o3d_mesh = o3d.geometry.TriangleMesh()
    o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
    o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)
    o3d_mesh.compute_vertex_normals()
    return o3d_mesh

def close_mesh_holes(mesh, join_components=False, min_component_faces=200, cap_area_threshold=50.0):
    mesh = o3d_to_trimesh(mesh)
    components = mesh.split(only_watertight=False) #splits the mesh into disconnected components, separate pieces of geometry that aren't connected by faces. The only watertight = False means that it includes both water tight and non-water tight componenets. 
    components = [c for c in components if len(c.faces) >= min_component_faces] #only keeps components with a certain number of triangle faces and above. Cleans up junk faces. 
    if not components:
        return mesh.copy()

    cleaned = trimesh.util.concatenate(components) #takes a list of meshes and merges their vertex and faces arrays into a single Trimesh object. Automatically remaps face indices properly during the join. 

    try:
        cleaned.update_faces(cleaned.nondegenerate_faces()) #removes degenerate triangles, triangles with zero area, repeated vertices, colinear points
        cleaned.update_faces(cleaned.unique_faces()) #removes duplicated faces
        cleaned.remove_infinite_values() #removes not a number or infinite values of vertex positions
        cleaned.process(validate=True) #runs trimesh's internal cleanup pipeline
    except Exception:
        pass

    mf = MeshFix(cleaned.vertices, cleaned.faces) #loads the mesh into a 'repair machine'
    mf.repair(verbose=False, joincomp=join_components) #closes holes by finding all the holes and filling them with new triangles, merging nearby pieces, removing problematic faces and reorienting the object. Tries to join separate pieces of the mesh that are close together. 

    new_mesh = trimesh.Trimesh(vertices=mf.v, faces=mf.f, process=False)
    
    o3d_mesh = trimesh_to_o3d(new_mesh)
    return o3d_mesh

def move_to_COM_of_mandible(file):
    mesh = o3d.io.read_triangle_mesh(file) #A mesh object is a 3D shape made up of points that connect to form triangles as faces. The 'vertices' is just a list of all the points, the 'triangles' are a list of the 3 points that make up the faces of the 3D object. This function loads the STL file into a mesh object.
    if not mesh.has_vertices(): #if the mesh object doesn't have proper points
        raise ValueError("Invalid mesh, check the STL file")
    center = mesh.get_center()
    mesh.translate(-center) #always move the object in the direction opposite to its current center
    T_translate = np.eye(4) #creates a 4x4 identity matrix because thats what open3d uses
    T_translate[:3,3] = -center #stores the translation matrix, its in the last column
    
    return mesh, T_translate


def pca_orient(mesh):
    #turn the points into a numPy array so it's easier to do maths with it.
    points = np.asarray(mesh.vertices)
    #find the mean and the centered points
    mean_point = np.mean(points, axis=0)
    centered_points = points - mean_point
    #find the covariance matrix
    cov_matrix = np.cov(centered_points.T)
    #find the eigenvalues and eigenvectors 
    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
    #sort the eigenvectors by descending eigenvalues
    idx = np.argsort(eigenvalues)[::-1] #np.argsort(eigenvalues) returns the indices that would sort the eigenvalues in ascending order. [::-1] reverses that list to make it descending order.
    eigenvectors = eigenvectors[: ,idx] #This reorders the columns of the eigenvectors matrix.
    #Rotate the mesh to align with it
    R = eigenvectors.T #creates a variable that we can actual use
    rotated_points = centered_points @ R.T #we want the rows to define where we go rather than the columns so we have to transpose it. the eigenvectors are initially in columns but we need it in rows in order for matrix multiplication to work correctly. 
    T_rotate = np.eye(4) #creates a 4x4 identity matrix because thats what open3d uses
    T_rotate[:3, :3] = R #stores the transformation matrix, its in the 3x3 in the top right
    
    rotated_mesh = o3d.geometry.TriangleMesh() #creates an empty 3d triangle mesh
    rotated_mesh.vertices = o3d.utility.Vector3dVector(rotated_points) #converts the x,y,z coordinates of the points to an open3D format
    rotated_mesh.triangles = mesh.triangles #this retains the shape of the faces of the objects although the points have been rotated
    rotated_mesh.compute_vertex_normals() #makes it look nice
    
    return rotated_mesh, T_rotate


def get_max_z(rotated_mesh):
    rotated_points = np.asarray(rotated_mesh.vertices)
    max_z = np.max(rotated_points[:, 2]) #the colon is looking at all rows of the points and we want the 3rd column i.e. z value, index 2.
    
    return max_z

def get_min_z(rotated_mesh):
    rotated_points = np.asarray(rotated_mesh.vertices)
    min_z = np.min(rotated_points[:, 2]) #the colon is looking at all rows of the points and we want the 3rd column i.e. z value, index 2
    
    return min_z

def finding_trim_plane(points):
    #construct the design matrix(see notes)
    X = np.column_stack((points[:, 0], points[:, 1], np.ones(len(points)))) #one column array of the x values, one of the y values and one of the 1s.
    z_values = points[:, 2]
    beta = np.linalg.lstsq(X, z_values, rcond=None)[0] #gives us 4 pieces of info, the 0 tells us we only want the value of beta.
    normal = np.array([beta[0], beta[1], -1.0]) # our normal is a,b,-1 because ax+by-z+d=0.  
    normal = normal / np.linalg.norm(normal) #normalises the vector. np.linalg.norm(normal), this bit finds the magnitude of vector and each component of the vector of the normal is divided by this so that the final normal vector has magnitude 1. 
    #remember how do we find the distance from a point to a plane? (P-P(0)).n. Our point on the plane is just gonna be the centroid point
    point_on_plane = np.mean(points, axis=0)

    return point_on_plane, normal

def trim_plane(mesh, point_on_plane, normal, keep_above=True):
    # Convert the mesh data to numpy arrays for easier computation
    vertices = np.asarray(mesh.vertices)  # shape (N, 3) — all 3D points
    triangles = np.asarray(mesh.triangles)  # shape (M, 3) — each row is a triplet of vertex indices

    # We'll build a new list of vertices and triangles for the trimmed mesh.
    # Start by copying over the original vertices; new ones will be added when triangles are sliced
    new_vertices = vertices.tolist()
    new_triangles = []

    # This function finds the 3D point along an edge where it crosses the plane.
    # v1 and v2 are endpoints of the edge; d1 and d2 are their signed distances from the plane.
    def intersect_edge(v1, v2, d1, d2):
        # Linear interpolation along the edge
        # If d1 is positive and d2 is negative, the edge crosses the plane in between.
        t = d1 / (d1 - d2)
        return v1 + t * (v2 - v1)

    # Go through every triangle in the mesh
    for tri in triangles:
        v_idxs = tri  # This triangle's vertex indices
        v = [vertices[i] for i in v_idxs]  # 3D coordinates of the triangle's vertices

        # Compute signed distances of each vertex from the plane
        # Using the plane equation: (point - point_on_plane) ⋅ normal
        # > 0 means above the plane, < 0 means below
        d = [(vi - point_on_plane) @ normal for vi in v]

        # Decide which side of the plane we’re keeping
        if keep_above:
            mask = [di > 0 for di in d]
        else:
            mask = [di < 0 for di in d]

        # Separate vertex indices into 'inside' (to keep) and 'outside' (to discard)
        inside = [i for i in range(3) if mask[i]]
        outside = [i for i in range(3) if not mask[i]]

        # CASE 1: All 3 vertices are inside the desired half-space → keep entire triangle
        if len(inside) == 3:
            new_triangles.append(v_idxs)

        # CASE 2: All 3 vertices are outside → discard the triangle (do nothing)
        elif len(inside) == 0:
            continue

        # CASE 3: One vertex is inside, two are outside → create one smaller triangle
        elif len(inside) == 1 and len(outside) == 2:
            # Get the indices of the vertices
            i0 = inside[0]
            i1, i2 = outside

            # Get the actual 3D points and distances from the plane
            v0 = v[i0]
            v1 = v[i1]
            v2 = v[i2]
            d0 = d[i0]
            d1 = d[i1]
            d2 = d[i2]

            # Intersect the two edges that connect the inside vertex to each outside vertex
            vi1 = intersect_edge(v0, v1, d0, d1)
            vi2 = intersect_edge(v0, v2, d0, d2)

            # Add the two new intersection points to the vertex list
            idx_vi1 = len(new_vertices)
            new_vertices.append(vi1)

            idx_vi2 = len(new_vertices)
            new_vertices.append(vi2)

            # Make a new triangle with the inside vertex and the two new intersection points
            new_triangles.append([v_idxs[i0], idx_vi1, idx_vi2])

        # CASE 4: Two vertices inside, one outside → create two new triangles
        elif len(inside) == 2 and len(outside) == 1:
            i0, i1 = inside
            i2 = outside[0]

            v0 = v[i0]
            v1 = v[i1]
            v2 = v[i2]
            d0 = d[i0]
            d1 = d[i1]
            d2 = d[i2]

            # Intersect the two edges from each inside vertex to the outside one
            vi0 = intersect_edge(v0, v2, d0, d2)
            vi1 = intersect_edge(v1, v2, d1, d2)

            # Add these two new vertices to the list
            idx_vi0 = len(new_vertices)
            new_vertices.append(vi0)

            idx_vi1 = len(new_vertices)
            new_vertices.append(vi1)

            # Now form two triangles to fill the clipped area (a quad split into 2 triangles)
            # Triangle 1: two original inside vertices + one intersection point
            new_triangles.append([v_idxs[i0], v_idxs[i1], idx_vi1])
            # Triangle 2: one inside vertex, and both intersection points
            new_triangles.append([v_idxs[i0], idx_vi1, idx_vi0])

        # CASE 5: Something went wrong (should never happen with triangle meshes)
        else:
            continue

    # Build a new Open3D TriangleMesh object from the trimmed vertex/triangle lists
    new_mesh = o3d.geometry.TriangleMesh()
    new_mesh.vertices = o3d.utility.Vector3dVector(np.array(new_vertices))
    new_mesh.triangles = o3d.utility.Vector3iVector(np.array(new_triangles))
    new_mesh.compute_vertex_normals()  # Recalculate normals to ensure proper shading

    return new_mesh

def keep_largest_cluster(mesh):
    triangle_clusters, cluster_n_triangles, _ = mesh.cluster_connected_triangles() #groups together triangles that share edges with one another. This works because before running the code we merged all the triangles with edges really close to one another that were previously disjointed. This fucntion returns 3 things, so we assign the first thing to be which cluster each triangle belongs to, the 2nd number tells us the number of triangles in each cluster, the final number is the number of triangles in each cluster. The final number is the surface area of each cluster but we're ignoring it. 
    triangle_clusters = np.asarray(triangle_clusters) #converts clusters into an array
    cluster_n_triangles = np.asarray(cluster_n_triangles) #converts triangles into an array

    largest_cluster_idx = np.argmax(cluster_n_triangles) #provides the index of the largest cluster
    triangles_to_keep = np.where(triangle_clusters == largest_cluster_idx)[0] #trinalge_clusters is an array where each triangle is given a label as to which cluster it belonds too. triangle_clsuters == largest_cluster_idx creates a boolean array where true is if the triangle belongs to the largest cluster. The np.where gives you the actual triangle indices of the triangles in the larges cluster.

    print(f"Keeping cluster {largest_cluster_idx} with {len(triangles_to_keep)} triangles")

    # Grab triangle indices without letting Open3D remesh
    triangles = np.asarray(mesh.triangles)[triangles_to_keep] #gets the triangle faces just from the largest cluster.
    vertices = np.asarray(mesh.vertices) #all the vertices from the original mesh

    # Keep only the vertices actually used
    used_vertex_indices = np.unique(triangles) #finds the vertices of the triangles in the largest cluster. 
    remapped_index = {old_idx: new_idx for new_idx, old_idx in enumerate(used_vertex_indices)} #remaps these retained vertices' indices to new ones. E.g. if a vertex had an index 3 but 1 and 2 were deleted because they were on the island, 3 is now 1.

    new_vertices = vertices[used_vertex_indices] #pulls out only the vertex coorginates used in the mesh.
    new_triangles = np.array([[remapped_index[idx] for idx in tri] for tri in triangles]) #remamps the index of the triangles just like the vertices. 

    # Build clean mesh
    cleaned = o3d.geometry.TriangleMesh()
    cleaned.vertices = o3d.utility.Vector3dVector(new_vertices)
    cleaned.triangles = o3d.utility.Vector3iVector(new_triangles)
    cleaned.compute_vertex_normals()

    return cleaned


def extract_loops(mesh, center, normal, num_angles = 150):
    
    points = np.asarray(mesh.vertices)
    vectors = points - center
    distances = vectors @ normal
    mask = np.abs(distances) < 1e-8
    points_on_plane = points[mask]
    vectors = vectors[mask]
    
    if np.allclose(normal, [0, 0, 1]):
        helper = [1,0, 0]
    else:
        helper = [0, 0, 1]
    
    x_axis = np.cross(normal, helper)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(normal, x_axis)
    y_axis /= np.linalg.norm(y_axis)

    x_coords = vectors @ x_axis
    y_coords = vectors @ y_axis
    
    
    
    points_2d = np.stack([x_coords, y_coords], axis = 1)
    
    x = points_2d[:, 0]
    y = points_2d[:, 1]
    theta = np.arctan2(y, x)
    r = np.sqrt(x**2 + y**2)
    
    theta = (theta + (2 * np.pi)) % (2 * np.pi)
    
    bins = np.linspace(0, 2 * np.pi, num_angles, endpoint = False) #creates evenly spaced angle bins, 360 bins in total.
    bin_indices = np.digitize(theta, bins) #finds which bin each angle belongs to

    inner_closest = {}
    outer_farthest = {}
    
    for i in range (len(points_2d)):
        b = bin_indices[i] #finds the bin number of each point i
        if b not in inner_closest or r[i] < inner_closest[b][1]: #if this bin hasn't been listed as the closest one or it's closer than the one currently in the 'inner_closest' list, replace it or add it to this list.
            inner_closest[b] = (points_2d[i], r[i])
        
            
        if b not in outer_farthest or r[i] > outer_farthest[b][1]: #if this bin hasn't been listed as the farthest one or it's further than the one currently in the 'outer_farthest' list, replace it or add it to this list.
            outer_farthest[b] = (points_2d[i], r[i])
            


    valid_bins = sorted(set(inner_closest.keys()) & set(outer_farthest.keys()))
    inner_loop_2d = np.array([inner_closest[b][0] for b in valid_bins])
    outer_loop_2d = np.array([outer_farthest[b][0] for b in valid_bins])
    
    inner_loop_3d = center + inner_loop_2d[:, 0][:, None] * x_axis + inner_loop_2d[:, 1][:, None] * y_axis
    outer_loop_3d = center + outer_loop_2d[:, 0][:, None] * x_axis + outer_loop_2d[:, 1][:, None] * y_axis
    
    all_loops = [inner_loop_3d, outer_loop_3d]


    print(f"🌀 Total loops detected: {len(all_loops)}")
    for i, loop in enumerate(all_loops):
        print(f"   Loop {i} → {len(loop)} points")
        
    return inner_loop_3d, outer_loop_3d, x_axis, y_axis

def build_cap(inner_loop, outer_loop):
    triangles = []
    vertices = []

    for i in range(len(inner_loop)):
        i_next = (i + 1) % len(inner_loop)

        v0 = inner_loop[i]
        v1 = outer_loop[i]
        v2 = outer_loop[i_next]
        v3 = inner_loop[i_next]

        idx0 = len(vertices)
        idx1 = idx0 + 1
        idx2 = idx0 + 2
        idx3 = idx0 + 3

        vertices.extend([v0, v1, v2, v3])
        triangles.append([idx0, idx1, idx2])
        triangles.append([idx0, idx2, idx3])

    mesh_cap = o3d.geometry.TriangleMesh()
    mesh_cap.vertices = o3d.utility.Vector3dVector(np.array(vertices))
    mesh_cap.triangles = o3d.utility.Vector3iVector(np.array(triangles))
    mesh_cap.triangles = o3d.utility.Vector3iVector(np.asarray(mesh_cap.triangles)[:, ::-1])

    
    mesh_cap.compute_vertex_normals()
    mesh_cap.orient_triangles()

    return mesh_cap

def merge(mesh, cap):
    vertices_cap = np.asarray(cap.vertices)
    vertices_mesh = np.asarray(mesh.vertices)
    triangles_cap = np.asarray(cap.triangles)
    triangles_mesh = np.asarray(mesh.triangles)
    
    merge_vertices = np.vstack((vertices_mesh, vertices_cap))

    # Shift cap triangle indices by number of vertices in mesh
    triangle_offset = len(vertices_mesh)
    new_triangles_cap = triangles_cap + triangle_offset

    # Combine triangles
    merge_triangles = np.vstack((triangles_mesh, new_triangles_cap))
    
    merged_mesh = o3d.geometry.TriangleMesh()
    merged_mesh.vertices = o3d.utility.Vector3dVector(merge_vertices)
    merged_mesh.triangles = o3d.utility.Vector3iVector(merge_triangles)
    merged_mesh.compute_vertex_normals()
    merged_mesh.orient_triangles()
    
    return merged_mesh
    
def repair(mesh):
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)

    # Pre-cleaning
    cleaned = o3d.geometry.TriangleMesh()
    cleaned.vertices = o3d.utility.Vector3dVector(vertices)
    cleaned.triangles = o3d.utility.Vector3iVector(faces)
    cleaned.remove_duplicated_vertices()
    cleaned.remove_duplicated_triangles()
    cleaned.remove_degenerate_triangles()
    cleaned.remove_non_manifold_edges()
    cleaned.remove_unreferenced_vertices()
    
    return cleaned

def filter_cap_by_ray_hit(cap_mesh, mandible_mesh):
    import trimesh
    import numpy as np

    cap_tm = trimesh.Trimesh(vertices=np.asarray(cap_mesh.vertices),faces=np.asarray(cap_mesh.triangles), process=False)
    
    mandible_tm = trimesh.Trimesh(vertices=np.asarray(mandible_mesh.vertices),faces=np.asarray(mandible_mesh.triangles), process=False)

    # Get all triangle vertex indices
    face_indices = np.asarray(cap_tm.faces)
    vertices = np.asarray(cap_tm.vertices)
    
    # For each triangle, get its 3 vertex positions and normal
    triangle_normals = cap_tm.face_normals
    centroids = cap_tm.triangles_center
    v0 = vertices[face_indices[:, 0]]
    v1 = vertices[face_indices[:, 1]]
    v2 = vertices[face_indices[:, 2]]

    # Use the same normal for all 3 rays in each triangle
    ray_dirs = -triangle_normals

    # Fire rays from v0, v1, v2
    hit0 = mandible_tm.ray.intersects_any(v0, ray_dirs)
    hit1 = mandible_tm.ray.intersects_any(v1, ray_dirs)
    hit2 = mandible_tm.ray.intersects_any(v2, ray_dirs)
    hit3 = mandible_tm.ray.intersects_any(centroids, ray_dirs)


    keep_mask = hit3 & hit0

    kept_faces = face_indices[keep_mask]

    filtered = o3d.geometry.TriangleMesh()
    filtered.vertices = cap_mesh.vertices
    filtered.triangles = o3d.utility.Vector3iVector(kept_faces)
    filtered.compute_vertex_normals()
    return filtered

for file in folder: 
    full_path = os.path.join(folder_path, file)
    if "lower" in file.lower():
        print("Moving to CoM...")
        mesh, T_translate = move_to_COM_of_mandible(full_path)
        print("Orienting via PCA...")
        rotated_mesh, T_rotate = pca_orient(mesh)
        print("finding point on plane & normal...")
        points = np.asarray(rotated_mesh.vertices)
        min_z = get_min_z(rotated_mesh)
        region = points[points[:, 2] <= min_z + 100]
        point_on_plane, normal = finding_trim_plane(region)
        if normal[2] < 0:
            normal = - normal
        
        print("Trimming...")
        new_mesh = trim_plane(rotated_mesh, point_on_plane, normal, keep_above=False)
        print("Num vertices:", len(new_mesh.vertices))
        print("Num triangles:", len(new_mesh.triangles))
        
        flipped_vertices = np.asarray(new_mesh.vertices) * np.array([1, 1, -1])
        new_mesh.vertices = o3d.utility.Vector3dVector(flipped_vertices)
        new_mesh.triangles = o3d.utility.Vector3iVector(np.asarray(new_mesh.triangles)[:, ::-1])     
        new_mesh.merge_close_vertices(1e-4)
        new_mesh.compute_vertex_normals()
        new_mesh.orient_triangles()
        
        print("Before delete_small_clusters():")
        clusters_before, counts_before, _ = new_mesh.cluster_connected_triangles()
        print(" - Cluster count:", len(np.unique(clusters_before)))
        print(" - Sizes:", counts_before)
        new_mesh = keep_largest_cluster(new_mesh)
        print("Unique clusters:", len(np.unique(np.asarray(new_mesh.cluster_connected_triangles()[0]))))
        
        triangles = np.asarray(new_mesh.triangles)
        vertices = np.asarray(new_mesh.vertices)
        inner_loop, outer_loop, x_axis, y_axis =  extract_loops(new_mesh, point_on_plane, normal, num_angles = 100)
        inner_loop[:, 2] *= -1 
        outer_loop[:, 2] *= -1
        cap = build_cap(inner_loop, outer_loop)
        cleaned_cap = filter_cap_by_ray_hit(cap, new_mesh)
        merged_mesh = merge(new_mesh, cleaned_cap)
        cleaned_mesh = repair(merged_mesh)
        cleaned_mesh.orient_triangles()
        cleaned_mesh.compute_vertex_normals()
        
        print("Saving...")
        file_name_no_ex = os.path.splitext(file)[0]
        output_file = f"{file_name_no_ex}_trimmed.stl" #creates a new file name with the base name + the extension
        o3d.io.write_triangle_mesh(output_file, cleaned_mesh)   
        
    elif "upper" in file.lower():
        print("Moving to CoM...")
        mesh, T_translate = move_to_COM_of_mandible(full_path)
        print("Orienting via PCA...")
        rotated_mesh, T_rotate = pca_orient(mesh)
        print("finding point on plane & normal...")
        points = np.asarray(rotated_mesh.vertices)
        max_z = get_max_z(rotated_mesh)
        region = points[points[:, 2] <= max_z - 10]
        point_on_plane, normal = finding_trim_plane(region)
        if normal[2] > 0:
            normal = - normal

        print("Trimming...")
        new_mesh = trim_plane(rotated_mesh, point_on_plane, normal, keep_above=True)
        
        print("Num vertices:", len(new_mesh.vertices))
        print("Num triangles:", len(new_mesh.triangles))
        
        new_mesh.triangles = o3d.utility.Vector3iVector(np.asarray(new_mesh.triangles)[:, ::-1]) #1. np.asarray(new_mesh.triangles). This converts the Open3D triangle data into a NumPy array. Each triangle is defined by 3 vertex indices: [v0, v1, v2]. 2. [:, ::-1] This reverses the order of those indices for every triangle. So [v0, v1, v2] becomes [v2, v1, v0]. 3. o3d.utility.Vector3iVector(...) Converts the new NumPy array back into Open3D format, so it can be assigned to the mesh.      
        new_mesh.merge_close_vertices(1e-4)
        new_mesh.compute_vertex_normals()
        new_mesh.orient_triangles()
        
        print("Before delete_small_clusters():")
        clusters_before, counts_before, _ = new_mesh.cluster_connected_triangles()
        print(" - Cluster count:", len(np.unique(clusters_before)))
        print(" - Sizes:", counts_before)
        new_mesh = keep_largest_cluster(new_mesh)
        print("Unique clusters:", len(np.unique(np.asarray(new_mesh.cluster_connected_triangles()[0]))))
    
        triangles = np.asarray(new_mesh.triangles)
        vertices = np.asarray(new_mesh.vertices)

        
        inner_loop, outer_loop, x_axis, y_axis =  extract_loops(new_mesh, point_on_plane, normal, num_angles = 120)
        cap = build_cap(inner_loop, outer_loop)
        cleaned_cap = filter_cap_by_ray_hit(cap, new_mesh)
        merged_mesh = merge(new_mesh, cleaned_cap)
        cleaned_mesh = repair(merged_mesh)
        cleaned_mesh.orient_triangles()
        cleaned_mesh.compute_vertex_normals()
        
        print("Saving...")
        file_name_no_ex = os.path.splitext(file)[0]
        output_file = f"{file_name_no_ex}_trimmed.stl" #creates a new file name with the base name + the extension
        o3d.io.write_triangle_mesh(output_file, cleaned_mesh)   
    else:
        continue