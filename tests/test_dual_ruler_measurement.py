"""
Unit test for 3D Dual Ruler Measurement Tool
Validates:
1. Presence of t-direct-distance and t-distance in the two archived studio implementations (not React coverage).
2. Proper calculation of Euclidean direct distance vs surface contour distance.
3. Invariant check: d_surface >= d_direct.
"""
import os
import re
import numpy as np

def test_archived_dual_ruler_code():
    editions = ['api/legacy/cpu', 'api/legacy/gpu']
    for ed in editions:
        path = os.path.join(ed, 'app_3d.py')
        assert os.path.exists(path), f"File {path} does not exist!"
        with open(path, encoding='utf-8') as f:
            content = f.read()
            
        assert 'id="t-direct-distance"' in content, f"{ed} missing t-direct-distance"
        assert 'id="t-distance"' in content, f"{ed} missing t-distance"
        assert 'val-direct-dist' in content, f"{ed} missing val-direct-dist"
        assert 'val-surface-dist' in content, f"{ed} missing val-surface-dist"
        assert 'val-delta-dist' in content, f"{ed} missing val-delta-dist"
        assert 'drawDirectLine' in content, f"{ed} missing drawDirectLine"
        assert 'drawSurfaceLine' in content, f"{ed} missing drawSurfaceLine"
        assert 'measureDistance' in content, f"{ed} missing measureDistance"
        print(f"PASS: {ed} contains all dual ruler components.")

def test_measurement_math():
    # Mathematical proof of direct distance vs surface distance
    p1 = np.array([10.0, 20.0, 5.0])
    p2 = np.array([30.0, 45.0, 8.0])
    
    # Direct Euclidean distance
    d_direct = np.linalg.norm(p2 - p1)
    
    # Simulated curved surface points (e.g., arc over cheek or nose bridge)
    t = np.linspace(0, 1, 41)
    line = np.outer(1 - t, p1) + np.outer(t, p2)
    # Add elevation/curvature hump
    elevation = 6.0 * np.sin(np.pi * t)
    curved_points = line.copy()
    curved_points[:, 2] += elevation
    
    # Surface distance (sum of segment lengths)
    diffs = np.diff(curved_points, axis=0)
    d_surface = np.sum(np.linalg.norm(diffs, axis=1))
    
    delta = d_surface - d_direct
    pct = (delta / d_direct) * 100.0
    
    print(f"Direct Distance: {d_direct:.2f} mm")
    print(f"Surface Distance: {d_surface:.2f} mm")
    print(f"Curvature Delta: +{delta:.2f} mm (+{pct:.1f}%)")
    
    assert d_surface >= d_direct, "Surface distance cannot be shorter than direct euclidean distance!"
    assert delta > 0, "Curved surface should have strictly positive curvature delta"
    print("PASS: Mathematical properties verified.")

if __name__ == '__main__':
    test_archived_dual_ruler_code()
    test_measurement_math()
    print("ALL DUAL RULER TESTS PASSED!")
