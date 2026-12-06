from tools.reconstruction.audit_training_data import audit


def test_many_camera_views_do_not_count_as_independent_test_people(tmp_path):
    for identity in ('a', 'b'):
        pilot = tmp_path / identity / 'pilot'
        frames = pilot / 'frames' / '000001'
        frames.mkdir(parents=True)
        (pilot / '000001.obj').touch()
        (pilot / 'KRT').touch()
        for camera in range(40):
            (frames / f'{camera}.png').touch()
    (tmp_path / 'empty_download').mkdir()
    result = audit(tmp_path)
    assert result['usable_identity_count'] == 2
    assert not result['identity_disjoint_train_validation_test_possible']
    assert not result['generalization_verified']
