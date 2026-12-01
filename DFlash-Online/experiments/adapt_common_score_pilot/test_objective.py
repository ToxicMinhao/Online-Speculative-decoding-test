"""Literal coefficient/gradient oracles for the fixed common-score allocator."""

import unittest

import torch

from experiments.adapt_low_continuation_cpu.test_allocation import model, native_for
from experiments.adapt_low_continuation_pilot.test_objective import QuietScores, response_fixture
from online_feedback.adaptive_continuation import FrozenDiscount
from online_feedback.common_continuation import (
    CommonContinuationRepair, CommonContinuationScore, common_pool_coefficients,
)
from online_feedback.graded_continuation import GradedContinuationRepair, GradedContinuationScore

RTOL, ATOL = 5e-6, 2e-7


def literal(beta, scores):
    """Independent form from the handoff, rather than reducer factors."""
    value = beta*(1+scores)
    return .5*beta+.5*beta.sum()*value/value.sum() if len(beta) else beta


def reduce_fixture(beta, high, scores, *, constant_losses=False, chunk_size=None):
    fkl,pair,native,numerator,nt,pt,moments = response_fixture(
        beta, high, scores, constant_losses=constant_losses)
    reducer = CommonContinuationRepair(QuietScores())
    slices = [slice(start,start+(chunk_size or len(beta)))
              for start in range(0,len(beta),chunk_size or max(len(beta),1))]
    reducer._rows = [(beta[sl],high[sl],scores[sl]) for sl in slices]
    if chunk_size:
        chunks=[]
        for sl in slices:
            h = beta[sl]*high[sl]*scores[sl]
            l = beta[sl]*~high[sl]*scores[sl]
            chunks.append((h.sum().detach(),(h*fkl[sl]).sum(),(h*pair[sl]).sum(),
                           l.sum().detach(),(l*fkl[sl]).sum(),(l*pair[sl]).sum()))
        moments=tuple(sum(items) for items in zip(*chunks))
    value,summary=reducer.reduce_response(numerator,moments,nt,pt,native)
    denominator=3+beta.sum()+1e-6
    gradients=torch.autograd.grad(value/denominator,(fkl,pair))
    return value,gradients,summary,numerator,reducer


class CommonObjectiveTests(unittest.TestCase):
    def assert_oracle(self,beta,high,scores,**kwargs):
        value,gradients,summary,_,reducer=reduce_fixture(beta,high,scores,**kwargs)
        expected=literal(beta,scores)
        fkl = torch.ones_like(beta) if kwargs.get('constant_losses') else torch.linspace(.2,2.,len(beta))
        pair = torch.ones_like(beta) if kwargs.get('constant_losses') else torch.linspace(.5,1.,len(beta))
        torch.testing.assert_close(value,4+(expected*(fkl+pair)).sum(),rtol=RTOL,atol=ATOL)
        for gradient in gradients:
            torch.testing.assert_close(gradient,expected/(3+beta.sum()+1e-6),rtol=RTOL,atol=ATOL)
        torch.testing.assert_close(reducer.last_allocation['common'],expected,rtol=RTOL,atol=ATOL)
        return value,gradients,summary,reducer

    def test_factorized_loss_and_both_leaf_gradients(self):
        beta=torch.tensor([1.,.8,.6,.3])
        high=torch.tensor([True,False,True,False]); scores=torch.tensor([.2,.1,.6,.4])
        self.assert_oracle(beta,high,scores)

    def test_random_pools_and_derived_bounds(self):
        generator=torch.Generator().manual_seed(20261201)
        for size in (1,2,7,17,512):
            beta=torch.exp(-torch.randint(0,15,(size,),generator=generator).float()/7)
            scores=torch.rand(size,generator=generator)
            for fraction in (0.,.5,1.):
                high=torch.rand(size,generator=generator)<fraction
                _,_,_,reducer=self.assert_oracle(beta,high,scores)
                candidate=reducer.last_allocation['common']
                tolerance=ATOL+RTOL*beta
                self.assertTrue(bool((candidate>=.75*beta-tolerance).all()))
                self.assertTrue(bool((candidate<=1.5*beta+tolerance).all()))
                torch.testing.assert_close(candidate.sum(),beta.sum(),rtol=2e-6,atol=ATOL)

    def test_equal_and_zero_scores_remove_mixed_native_high_bonus(self):
        beta=torch.tensor([1.,.7,.3]); high=torch.tensor([True,False,False])
        for score in (0.,.3,1.):
            _,gradients,summary,reducer=self.assert_oracle(beta,high,torch.full_like(beta,score))
            torch.testing.assert_close(gradients[0],beta/(3+beta.sum()+1e-6),rtol=RTOL,atol=ATOL)
            self.assertGreater(summary['common_moved_mass_vs_native'],0)
            self.assertTrue(summary['common_equal_score'])
            self.assertFalse(torch.equal(reducer.last_allocation['common'],reducer.last_allocation['native']))

    def test_empty_pool_retains_original_numerator_object(self):
        beta=torch.empty(0); high=torch.empty(0,dtype=torch.bool); scores=torch.empty(0)
        _,_,native,numerator,nt,pt,tt=response_fixture(beta,high,scores)
        reducer=CommonContinuationRepair(QuietScores())
        value,summary=reducer.reduce_response(numerator,tt,nt,pt,native)
        self.assertIs(value,numerator)
        self.assertEqual(summary['common_repair_count'],0)
        self.assertEqual(summary['continuation_total_correction'],0)

    def test_singleton_coefficients_are_beta_for_both_roles(self):
        for high in (torch.tensor([True]),torch.tensor([False])):
            for score in (0.,.7,1.):
                _,_,_,reducer=self.assert_oracle(torch.tensor([.6]),high,torch.tensor([score]))
                torch.testing.assert_close(reducer.last_allocation['common'],torch.tensor([.6]),rtol=RTOL,atol=ATOL)

    def test_all_high_and_all_low_redistribute_when_scores_differ(self):
        beta=torch.ones(3); scores=torch.tensor([0.,.3,1.])
        for high in (torch.ones(3,dtype=torch.bool),torch.zeros(3,dtype=torch.bool)):
            _,_,summary,_=self.assert_oracle(beta,high,scores)
            self.assertGreater(summary['common_moved_mass_vs_beta'],0)

    def test_zero_low_moment_does_not_restore_high_only_allocator(self):
        beta=torch.tensor([1.,.8,.6]); high=torch.tensor([True,False,True])
        scores=torch.tensor([.2,0.,.8])
        _,_,summary,reducer=self.assert_oracle(beta,high,scores)
        self.assertGreater(summary['common_moved_mass_vs_joint_gated'],0)
        self.assertFalse(torch.equal(reducer.last_allocation['common'],reducer.last_allocation['joint_gated']))

    def test_zero_scalar_correction_retains_nonzero_derivatives(self):
        beta=torch.ones(3); high=torch.zeros(3,dtype=torch.bool); scores=torch.tensor([0.,0.,1.])
        value,gradients,summary,numerator,_=reduce_fixture(beta,high,scores,constant_losses=True)
        self.assertTrue(torch.equal(value,numerator))
        self.assertEqual(summary['continuation_total_correction'],0)
        self.assertFalse(torch.equal(gradients[0],beta/(6+1e-6)))
        torch.testing.assert_close(gradients[0],torch.tensor([.875,.875,1.25])/(6+1e-6),rtol=RTOL,atol=ATOL)

    def test_role_relabeling_changes_native_terms_but_not_final_loss(self):
        beta=torch.tensor([1.,.8,.6,.3]); scores=torch.tensor([.1,.7,.2,.4])
        roles=(torch.tensor([True,False,True,False]),torch.zeros(4,dtype=torch.bool),torch.ones(4,dtype=torch.bool))
        results=[reduce_fixture(beta,high,scores) for high in roles]
        for value,gradients,_,_,_ in results[1:]:
            torch.testing.assert_close(value,results[0][0],rtol=RTOL,atol=ATOL)
            for actual,expected in zip(gradients,results[0][1]):
                torch.testing.assert_close(actual,expected,rtol=RTOL,atol=ATOL)

    def test_whole_response_and_split_head_chunks_agree(self):
        beta=torch.linspace(.2,1.,19); high=torch.arange(19)%3==0; scores=torch.linspace(0.,.8,19)
        whole=reduce_fixture(beta,high,scores)
        for size in (1,8,16):
            chunked=reduce_fixture(beta,high,scores,chunk_size=size)
            torch.testing.assert_close(chunked[0],whole[0],rtol=RTOL,atol=ATOL)
            for actual,expected in zip(chunked[1],whole[1]):
                torch.testing.assert_close(actual,expected,rtol=RTOL,atol=ATOL)
            self.assertEqual(chunked[2]['common_repair_count'],19)

    def test_common_ratios_are_monotone_and_coefficients_detached(self):
        beta=torch.tensor([.2,1.,.3,.8],requires_grad=True)
        scores=torch.tensor([.9,0.,.4,.1],requires_grad=True)
        candidate=common_pool_coefficients(beta,scores)
        self.assertFalse(candidate.requires_grad)
        ratios=(candidate/beta.detach())[scores.argsort()]
        self.assertTrue(bool((ratios.diff()>=-ATOL).all()))

    def test_same_score_comparison_metrics_are_exact_pool_movements(self):
        beta=torch.tensor([1.,.7,.4]); high=torch.tensor([True,False,True]); scores=torch.tensor([.2,.1,.6])
        _,_,summary,_,reducer=reduce_fixture(beta,high,scores)
        data=reducer.last_allocation
        for key in ('beta','native','joint_gated','joint_soft'):
            difference=data['common']-data[key]
            self.assertEqual(summary['common_moved_mass_vs_'+key],difference.abs().sum()*.5)
            self.assertEqual(summary['common_moved_share_vs_'+key],difference.abs().sum()*.5/beta.sum())
            self.assertEqual(summary['common_high_mass_change_vs_'+key],difference[high].sum())
            self.assertEqual(summary['common_low_mass_change_vs_'+key],difference[~high].sum())
        self.assertTrue(all(not value.requires_grad for value in data.values()))

    def test_eos_repair_retains_loss_without_followers_or_recompute_rows(self):
        labels=torch.arange(16).reshape(1,16)
        logits=torch.full((1,16,32),-4.,dtype=torch.bfloat16)
        logits.scatter_(-1,labels.unsqueeze(-1),2.)
        logits[0,3,31]=4.  # First error is the canonical EOS, so score is zero.
        proposals=logits.argmax(-1)
        weights=torch.ones((1,16)); weights[:,0]=0
        selection=torch.zeros_like(weights,dtype=torch.bool); selection[:,1:4]=True
        errors=torch.zeros_like(selection); errors[:,3]=True
        fkl=torch.ones_like(weights,requires_grad=True); pair=torch.ones(1,requires_grad=True)
        provider=CommonContinuationScore(FrozenDiscount('ADAPT',model()))
        reducer=CommonContinuationRepair(provider)
        with reducer.collect_response():
            terms=reducer.chunk_terms(logits,fkl,proposals,labels,weights,selection,(errors,pair),eos_token_ids=(3,))
        repeated=reducer.chunk_terms(logits,fkl,proposals,labels,weights,selection,(errors,pair),eos_token_ids=(3,))
        self.assertEqual(len(reducer._rows),1)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(terms,repeated)))
        self.assertFalse(terms[0].requires_grad); self.assertFalse(terms[3].requires_grad)
        self.assertTrue(terms[1].requires_grad and terms[4].requires_grad)
        self.assertEqual(float(reducer._rows[0][2].sum()),0)
        beta=torch.ones(1); high=torch.zeros(1,dtype=torch.bool); native=native_for(beta,high)
        nt=[fkl.new_zeros(())]*11; nt[7]=fkl[errors].sum()
        value,_=reducer.reduce_response(nt[7]+pair.sum(),terms,nt,(pair.sum(),pair.new_zeros(()),pair.new_zeros(())),native)
        gradient=torch.autograd.grad(value,(fkl,pair))
        self.assertEqual(float(gradient[0][0,3]),1.)
        self.assertEqual(int(torch.count_nonzero(gradient[0])),1)
        self.assertEqual(float(gradient[1][0]),1.)
        self.assertEqual(len(reducer._rows),0)
        self.assertEqual(reducer.last_allocation['score'].tolist(),[0.])

    def test_consecutive_responses_and_empty_pool_replace_compact_state(self):
        reducer=CommonContinuationRepair(QuietScores())
        for score_values in ([.1,.5],[],[0.,.2,.9]):
            beta=torch.ones(len(score_values)); high=torch.arange(len(beta))%2==0
            scores=torch.tensor(score_values)
            with reducer.collect_response():
                reducer._rows=[(beta,high,scores)]
            fkl,pair,native,numerator,nt,pt,tt=response_fixture(beta,high,scores)
            value,summary=reducer.reduce_response(numerator,tt,nt,pt,native)
            self.assertEqual(len(reducer.last_allocation['beta']),len(beta))
            self.assertEqual(summary['common_repair_count'],len(beta))
            self.assertEqual(reducer._rows,[])
            if len(beta):
                gradients=torch.autograd.grad(value/(3+beta.sum()+1e-6),(fkl,pair))
                for gradient in gradients:
                    torch.testing.assert_close(gradient,literal(beta,scores)/(3+beta.sum()+1e-6),rtol=RTOL,atol=ATOL)

    def test_common_score_inherits_exact_existing_scoring(self):
        self.assertIs(CommonContinuationScore.__call__,GradedContinuationScore.__call__)
        self.assertIs(CommonContinuationRepair.chunk_terms,GradedContinuationRepair.chunk_terms)


if __name__=='__main__':
    unittest.main()
