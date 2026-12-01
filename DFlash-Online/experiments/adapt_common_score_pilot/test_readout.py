"""Same causal forecasts, new role-independent allocator on native-shaped blocks."""
from copy import deepcopy
from unittest import TestCase,main
from unittest.mock import patch

import numpy as np
import torch

from experiments.adapt_low_continuation_pilot.test_history import compact,model
from experiments.adapt_low_continuation_cpu.test_records import block
from online_feedback.adaptive_continuation import FrozenDiscount
from online_feedback.rng import capture_rng
from . import readout as R


def forecast(receipt,binding):
    discounts={name:FrozenDiscount('ADAPT',model()) for name in ('CONST','ADAPT')}
    return R.score_predictions(receipt,binding,discounts,'J5',shadow_model=model(-1.),shadow_version='P5',low_constant=.3)


class ReadoutTests(TestCase):
    def test_common_views_keep_pre_event_forecasts_and_rng(self):
        receipt,binding=compact(['XXCXC','CXCXC','CCC'])
        before=capture_rng();result=forecast(receipt,binding);after=capture_rng()
        self.assertEqual(set(result['allocations']),{'CURRENT','JOINT_SOFT','JOINT_GATED','NATIVE','BETA','COMMON_SCORE'})
        self.assertEqual([(r['anchor'],r['position'],r['role']) for r in result['followers']],[(10,3,'LOW'),(10,5,'LOW'),(11,5,'HIGH')])
        self.assertTrue(all('target' not in row for row in result['followers']))
        self.assertEqual(before['python'],after['python'])
        np.testing.assert_array_equal(before['numpy'][1],after['numpy'][1])
        self.assertTrue(torch.equal(before['torch'],after['torch']))
        beta=np.asarray(result['allocations']['BETA']['coefficients'])
        common=np.asarray(result['allocations']['COMMON_SCORE']['coefficients'])
        self.assertAlmostEqual(common.sum(),beta.sum(),places=6)
        self.assertTrue(np.all(common>=.75*beta-2e-7))
        self.assertTrue(np.all(common<=1.5*beta+2e-7))
        self.assertFalse(result['role_labels_used_for_allocation'])
        self.assertTrue(all(b['scores']['COMMON_SCORE']==b['scores']['JOINT_SOFT'] for b in result['blocks']))

    def test_zero_score_mixed_roles_cancel_native_bonus(self):
        receipt,binding=compact(['XCX','XXC'])
        receipt['blocks']=[block('XCX',[0,0,0]),block('XXC',[0,0,0])]
        result=forecast(receipt,binding)
        beta=result['allocations']['BETA']['coefficients']
        self.assertEqual(result['allocations']['COMMON_SCORE']['coefficients'],beta)
        self.assertNotEqual(result['allocations']['NATIVE']['coefficients'],beta)

    def test_empty_and_correct_only_responses(self):
        for patterns in ([],['CCC']):
            receipt,binding=compact(patterns)
            result=forecast(receipt,binding)
            self.assertEqual(result['allocations']['COMMON_SCORE']['coefficients'],[])
            self.assertEqual(result['followers'],[])

    def test_join_reuses_saved_forecasts_and_new_child_labels(self):
        before,binding=compact(['XXCXC','CXCXC'])
        after,_=compact(['CCCXC','XCCCC'])
        saved=forecast(before,binding)
        data=dict(bindings=[binding],before={'response':before},after={'response':after},
                  forecasts={'response':saved},predictor_version='J5',costs={})
        with patch.object(R.joint.original,'load_stage',return_value=data):
            bucket=R.complete_transition('unused',event=5)
        self.assertEqual([r['target'] for r in bucket['rows']],[1,0,0])
        self.assertEqual(bucket['rows'][0]['features'],saved['followers'][0]['features'])
        self.assertEqual(bucket['paired_blocks'][1]['lost_prefix'],1)
        self.assertEqual(set(bucket['prospective_metrics']),{'HIGH','LOW'})


if __name__=='__main__':main()
