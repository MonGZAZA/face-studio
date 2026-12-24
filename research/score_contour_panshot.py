"""Run the frozen nasal-contour refinement on Pan Shot final five-photo sets.

Pan Shot has no held-out calibrated cameras, so this is an independent real-photo
benchmark against its frontal Kinect depth reference. Camera poses are estimated
from the UVFaceFusion correspondences using the same procedure as Face Studio.
"""
import json
from pathlib import Path
import cv2
import numpy as np

from dense_ply_io import read_ply
from ratio_multiview_refinement import photo_correspondences, register_to_cameras, refine_nose
from ratio_uv_anchors import estimate_uv_cameras
from score_dense_benchmark import measure, reference_anchors


def main(root=Path('research-data'), capture_name='pan-shot-final'):
    data = Path(root); capture = data / capture_name
    manifest = json.loads((capture / 'input-manifest.json').read_text())
    references = json.loads((capture / 'reference-results.json').read_text())['subjects']
    scalar = json.loads((data / 'cross-dataset-ratios.json').read_text())['ast_face']['frozen_calibration_for_external']['UVFaceFusion']
    template, faces = read_ply(data / 'UVFaceFusion/assets/canonical_mesh_flame.ply')
    uvs = np.load(data / 'UVFaceFusion/assets/canonical_mesh_flame_uvs.npy', allow_pickle=False)
    anchors = reference_anchors(template, faces, uvs)
    run = data / 'dense-benchmark/uvfacefusion' / f'{capture_name}-all'
    rows = []
    for item in manifest['rows']:
        subject = item['subject']; folder = run / 'subjects' / str(subject)
        frames = [cv2.imread(str(capture / 'captures' / str(subject) / f'{i}.png')) for i in range(5)]
        if any(x is None for x in frames):
            continue
        sizes = [x.shape[1::-1] for x in frames]
        vertices, returned_faces = read_ply(folder / 'result.ply')
        if not np.array_equal(returned_faces, faces):
            raise ValueError(f'unexpected topology for {subject}')
        ids, pixels = photo_correspondences(folder, template, uvs, frames)
        cameras, camera_residual = estimate_uv_cameras(vertices[ids], pixels, sizes)
        mesh, registration = register_to_cameras(vertices, cameras, ids, pixels)
        _, initial = measure(mesh, anchors)
        extrinsics=[]; intrinsics=[]
        for projection in cameras:
            k, r, c, *_ = cv2.decomposeProjectionMatrix(projection)
            k = k / k[2, 2]
            t = -r @ (c[:3, 0] / c[3, 0])
            intrinsics.append(k); extrinsics.append(np.c_[r, t])
        refined, diagnostics = refine_nose(mesh, faces, initial[:2], np.asarray(extrinsics),
                                           np.asarray(intrinsics), frames)
        raw = float(np.linalg.norm(initial[0]-initial[1]) / np.linalg.norm(initial[2]-initial[3]))
        contour = float(np.linalg.norm(refined[1]-refined[0]) / np.linalg.norm(initial[3]-initial[2]))
        ref = references[str(subject)]
        if 'ratio' not in ref: continue
        truth=float(ref['ratio'])
        support=sum(len(v) for v in diagnostics.get('active_view_sides', [])) if isinstance(diagnostics.get('active_view_sides'), list) else 0
        # diagnostics stores [view, side, count] in current refinement output.
        if diagnostics.get('active_view_sides'):
            support=sum(int(x[2]) for x in diagnostics['active_view_sides'])
        rows.append({'subject':subject,'truth_ratio':truth,'uv_ratio':raw,'contour_ratio':contour,
                     'uv_error_percent':abs(raw/truth-1)*100,'contour_error_percent':abs(contour/truth-1)*100,
                     'calibrated_uv_error_percent':abs(raw*scalar/truth-1)*100,
                     'calibrated_contour_error_percent':abs(contour*scalar/truth-1)*100,
                     'support':support,'diagnostics':diagnostics,'camera_residual':camera_residual,
                     'registration':registration})
    out={'dataset':capture_name,'support_threshold':40,'rows':rows}
    (capture/'contour-results.json').write_text(json.dumps(out, indent=2)+'\n')
    for threshold in (0,40):
        chosen=[r['calibrated_contour_error_percent'] if r['support']>=threshold else r['calibrated_uv_error_percent'] for r in rows]
        print('threshold',threshold,'n',len(chosen),'calibrated MAPE',round(float(np.mean(chosen)),3),
              'UV',round(float(np.mean([r['calibrated_uv_error_percent'] for r in rows])),3))

if __name__ == '__main__':
    main()
