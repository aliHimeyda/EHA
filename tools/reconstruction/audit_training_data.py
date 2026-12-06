"""Inventory extracted calibrated scan pairs without mistaking camera views for identities."""
import argparse
import json
from pathlib import Path


def audit(root):
    subjects = []
    for subject in sorted(root.iterdir()):
        if not subject.is_dir():
            continue
        pilot = subject / 'pilot'
        records = []
        for mesh in sorted(pilot.glob('*.obj')):
            images = sorted((pilot / 'frames' / mesh.stem).glob('*.png'))
            records.append({'frame': mesh.stem, 'mesh': str(mesh),
                            'camera_images': len(images),
                            'calibration_present': (pilot / 'KRT').is_file(),
                            'usable_pair': len(images) >= 3 and (pilot / 'KRT').is_file()})
        subjects.append({'identity': subject.name, 'frames': records})
    usable = [s['identity'] for s in subjects if any(f['usable_pair'] for f in s['frames'])]
    return {'subjects': subjects, 'usable_identity_count': len(usable),
        'identity_disjoint_train_validation_test_possible': len(usable) >= 3,
        'training_started': False, 'generalization_verified': False,
        'note': 'Three identities are only a split feasibility minimum, not evidence of generalization. '
                'Keep every frame/camera of one person in the same partition. '
                'Require scan nose coverage, calibration checks and a larger unseen-person test set '
                'before tuning or claiming improvement. Archives are not counted as extracted examples.'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    report = audit(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k != 'subjects'}, indent=2))
