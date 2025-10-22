#!/usr/bin/env python3
"""
Test script to verify PLY loading functionality
"""

import os
import sys
from plyfile import PlyData
import numpy as np

def test_ply_loading():
    """Test PLY file loading"""
    ply_path = "/nas2/home/yifanzhou/DJI_project/submit/gaussian-splatting-skybox-cubmap-skygs/mini-splatting/ms/outputs/vanke_c2_300/point_cloud/iteration_30000/point_cloud.ply"
    
    print(f"📦 Testing PLY loading from {ply_path}")
    
    try:
        # Load PLY data
        plydata = PlyData.read(ply_path)
        vertices = plydata['vertex']
        
        print(f"✅ PLY file loaded successfully")
        print(f"   - Number of vertices: {len(vertices)}")
        
        # Get the actual data array
        if hasattr(vertices, 'data'):
            vertices_data = vertices.data
        else:
            vertices_data = vertices
            
        print(f"   - Field names: {vertices_data.dtype.names}")
        
        # Test field access
        xyz = np.stack((np.asarray(vertices_data["x"]),
                       np.asarray(vertices_data["y"]),
                       np.asarray(vertices_data["z"])), axis=1)
        print(f"   - XYZ shape: {xyz.shape}")
        
        # Test feature fields
        field_names = vertices_data.dtype.names
        if "f_dc_0" in field_names:
            print("   - Using separate field format")
            features_dc = np.stack((np.asarray(vertices_data["f_dc_0"]),
                                  np.asarray(vertices_data["f_dc_1"]),
                                  np.asarray(vertices_data["f_dc_2"])), axis=1)
            print(f"   - Features DC shape: {features_dc.shape}")
            
            # Test f_rest fields
            f_rest_fields = [f for f in field_names if f.startswith("f_rest_")]
            f_rest_fields.sort()
            print(f"   - F_rest fields: {f_rest_fields}")
            print(f"   - Number of f_rest fields: {len(f_rest_fields)}")
            
            if len(f_rest_fields) >= 9:
                features_rest = np.stack([np.asarray(vertices_data[f]) for f in f_rest_fields[:9]], axis=1)
                print(f"   - Features rest shape: {features_rest.shape}")
            else:
                print(f"   - Warning: Only {len(f_rest_fields)} f_rest fields found")
        else:
            print("   - Using standard field format")
        
        print("✅ PLY loading test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ PLY loading failed: {e}")
        return False

if __name__ == "__main__":
    success = test_ply_loading()
    sys.exit(0 if success else 1)
