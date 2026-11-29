"""Bounded work accounting and stage-specific storage admission for this pilot."""
from pathlib import Path
import shutil
import time

from experiments.repair_conditional_kl_pilot.resources import Ledger, read
from experiments.bounded_prefix_allocation.runtime import allocated_bytes
from online_feedback.storage import write_json
from experiments.ok_coding.storage import identity
from experiments.continuation_repair_pilot.configuration import digest

ARMS = ('TAIL', 'CONST', 'ADAPT')
RESERVE = 400_000_000_000


def verify_sealed_inputs(plan):
    """Check compact protocol inputs, without rescanning model-sized artifacts."""
    payload = {key: value for key, value in plan.items() if key != 'binding'}
    if digest(payload) != plan['binding']:
        raise ValueError('The sealed pilot plan changed')
    paths = [plan[key] for key in ('feedback_inputs', 'evaluation_inputs',
        'discount_model', 'parent_config', 'original_config', 'canonicals', 'warmup_canonicals')]
    paths.extend(plan['configs'].values())
    for path in paths:
        if identity(path) != plan['sealed_files'][path]:
            raise ValueError('A sealed predictor, configuration or input changed: ' + path)
    return dict(status='passed', checked_files=len(paths), binding=plan['binding'])


def boundary(plan, *, remaining_write_bytes=0):
    free = shutil.disk_usage(plan['root']).free
    receipt = dict(free_bytes=free, reserve_bytes=RESERVE,
                   remaining_write_bytes=remaining_write_bytes, epoch=time.time())
    if free - remaining_write_bytes < RESERVE:
        raise RuntimeError('Remaining pilot writes would cross the 400 GB reserve')
    return receipt


def admit_training(plan):
    """The complete three-endpoint peak is checked after actual pool size is known."""
    root = Path(plan['root'])
    recovery = plan['parent_recovery_identity']['bytes']
    export = plan['parent_export_identity']['bytes']
    # Fresh outputs have no old state to overlap. Include growing receipts,
    # model-publication helpers and compiler growth beyond existing caches.
    remaining = 3 * (recovery + export) + 4_000_000_000
    receipt = boundary(plan, remaining_write_bytes=remaining)
    receipt.update(status='passed', stage='all_training_readouts_and_serving',
                   current_run_bytes=allocated_bytes([str(root)]),
                   final_recoveries=3, final_exports=3,
                   assumed_retirement='none; common features and all endpoints retained')
    write_json(root/'TRAINING_STORAGE_ADMISSION.json', receipt)
    return receipt


class AdamLedger:
    """Record an application before Adam, then commit its completion afterward."""
    def __init__(self, path, *, phase, arm=None):
        self.path, self.phase, self.arm = Path(path), phase, arm

    def reserve(self, arm):
        state = read(self.path) if self.path.exists() else dict(calls=[])
        if arm not in ARMS or self.phase not in ('qualification', 'training'):
            raise ValueError('Unknown arm or optimizer phase')
        count = sum(r['phase'] == self.phase and r['arm'] == arm for r in state['calls'])
        cap = 1 if self.phase == 'qualification' else 128
        if count >= cap or (self.arm is not None and self.arm != arm):
            raise ValueError('Declared optimizer budget exhausted')
        token = len(state['calls'])
        state['calls'].append(dict(token=token, phase=self.phase, arm=arm,
                                  status='attempted', epoch=time.time()))
        write_json(self.path, state)
        return token

    def complete(self, token):
        state = read(self.path)
        state['calls'][token].update(status='completed', completed_epoch=time.time())
        write_json(self.path, state)
