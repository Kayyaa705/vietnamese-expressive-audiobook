"""Process-local FiLM mask repair and auditable binding to unchanged V5 workers.

No original source is edited. Importing this module performs no model work.
The parent session retains its position validation, checkpoint immutability,
hook implementation, conditioning, and cleanup semantics.
"""
from __future__ import annotations

import hashlib
import inspect
import sys
from collections import Counter
from pathlib import Path

POLICY = 'v7-global-and-temporal-film-only-on-valid-target-predicting-rows-v1'
_installed = None


def install(cfg, stage):
    """Patch session aliases before work; return a CPU-serializable audit handle."""
    global _installed
    if _installed is not None:
        if _installed['stage'] != stage:
            raise RuntimeError('One stage per subprocess is required')
        return _installed
    import torch
    import v4_temporal
    from v4_verify import weight_hash
    from emotion_v10_hardnegative.workflow import read, save, sha

    original = v4_temporal.TemporalFiLMSession
    original_adapter = v4_temporal.TemporalSemanticFiLM
    summary = Counter(sessions=0, position_updates=0, gradient_hook_calls=0,
                      no_grad_hook_calls=0, total_rows=0, target_rows=0,
                      masked_negative_rows=0, forbidden_selected_rows=0)
    examples = []
    source_hashes = dict(cfg['v9_source_hashes'])
    evidence = {'stage': stage, 'mask_policy': POLICY, 'source_sha256': source_hashes,
        'parent_session_source_sha256': sha(inspect.getfile(original)),
        'parent_session_class': original.__module__ + '.' + original.__qualname__,
        'patch_kind': 'process-local subclass; parent set_positions called first',
        'checkpoint_immutability': 'Parent rejects updates after any gradient-enabled hook forward',
        'patched_aliases': [], 'summary': summary, 'examples': examples}

    class TargetRowFiLMSession(original):
        mask_policy = POLICY

        def set_positions(self, frame_positions, mask=None):
            # The parent's immutable-position guard and all input checks run
            # before any mask can change, including during GC recomputation.
            super().set_positions(frame_positions, mask)
            target = self.frame_positions >= 0
            supplied = self.mask
            self.mask = target.detach().clone() if supplied is None else (supplied & target).detach().clone()
            forbidden = int((self.mask & ~target).sum().item())
            if forbidden:
                raise AssertionError('FiLM selected a negative frame position')
            total = self.frame_positions.numel()
            eligible = int(target.sum().item())
            effective = int(self.mask.sum().item())
            summary.update(position_updates=1, total_rows=total, target_rows=effective,
                           masked_negative_rows=total-eligible, forbidden_selected_rows=forbidden)
            if len(examples) < 18:
                example = {'shape': list(target.shape), 'total_rows': total,
                    'nonnegative_positions': eligible, 'effective_mask_rows': effective,
                    'negative_positions': total-eligible, 'supplied_mask': supplied is not None,
                    'forbidden_selected_rows': forbidden,
                    'frame_positions_sha256': hashlib.sha256(
                        self.frame_positions.cpu().contiguous().numpy().tobytes()).hexdigest(),
                    'effective_mask_sha256': hashlib.sha256(
                        self.mask.cpu().contiguous().numpy().tobytes()).hexdigest()}
                if len(examples)<3:
                    example.update(frame_positions=self.frame_positions.cpu().tolist(),
                        effective_mask=self.mask.cpu().tolist(),
                        supplied_mask_values=None if supplied is None else supplied.cpu().tolist())
                examples.append(example)

        def __enter__(self):
            value = super().__enter__()
            summary.update(sessions=1)
            self._audit_positions = self.frame_positions.detach().clone()
            self._audit_mask = self.mask.detach().clone()
            # Observe layer applications. Non-reentrant checkpoint early-stop
            # may skip this post-parent observer; authoritative replay counts
            # are the parent's self.calls captured in __exit__ below.
            def observed(module, inputs, output):
                name = 'gradient_hook_calls' if torch.is_grad_enabled() else 'no_grad_hook_calls'
                summary.update({name: 1})
            for index in self.adapter.layers:
                self.handles.append(self.model.semantic_backbone.layers[index].register_forward_hook(observed))
            return value

        def __exit__(self, *unused):
            try:
                if hasattr(self,'_audit_positions') and self._gradient_forward:
                    if (not torch.equal(self.frame_positions,self._audit_positions)
                            or not torch.equal(self.mask,self._audit_mask)):
                        raise AssertionError('Gradient session mask/positions changed before checkpoint replay completed')
                    summary.update(gradient_sessions=1,
                        gradient_parent_hook_calls=sum(self.calls.values()),
                        checkpoint_recomputed_sessions=int(all(n>=2 for n in self.calls.values())),
                        checkpoint_positions_mask_unchanged_sessions=1)
            finally:
                super().__exit__(*unused)

    # Patch the defining module before imports that bind aliases.
    v4_temporal.TemporalFiLMSession = TargetRowFiLMSession
    evidence['patched_aliases'].append('v4_temporal.TemporalFiLMSession')
    from emotion_v5 import training, diagnostics
    HARD_NEGATIVE_MAP={'angry':'happy','disgust':'angry','fear':'angry','happy':'angry','sad':'surprise','surprise':'sad'}
    training.NEGATIVE_POLICY='train-selected-fixed-map-v1'
    def selected_hard_negative(labels, trained_emotions, committed_step=0):
        trained=set(trained_emotions)
        source=labels.detach().cpu().tolist()
        values=[]
        for value in source:
            emotion=v4_temporal.EMOTIONS[int(value)]
            negative=HARD_NEGATIVE_MAP.get(emotion)
            if negative is None or negative not in trained or negative==emotion:
                raise ValueError('No TRAIN-selected hard negative for '+emotion)
            values.append(v4_temporal.EMOTIONS.index(negative))
        return torch.tensor(values,dtype=labels.dtype,device=labels.device)
    training.wrong_trained_labels=selected_hard_negative
    evidence['negative_policy']='train-selected-fixed-map-v1'
    evidence['hard_negative_map']=dict(HARD_NEGATIVE_MAP)
    from emotion_v6_matched import teacher_diagnostics
    for module in (training, diagnostics, teacher_diagnostics):
        module.TemporalFiLMSession = TargetRowFiLMSession
        evidence['patched_aliases'].append(module.__name__ + '.TemporalFiLMSession')
    # Inference imports its session locally from v4_temporal on every call.
    evidence['inference_resolution'] = 'v4_inference.Synthesizer.generate_codes imports patched v4_temporal at call time'

    binding = {'mask_policy': POLICY, 'source_sha256': source_hashes,
               'baseline_config_sha256': cfg['baseline_config_sha256'],
               'configuration_sha256': sha(cfg['_config_path']),
               'contrastive_weight': cfg['temporal_contrastive_weight'],
               'comparison_initial_state_file_sha256': sha(Path(cfg['comparison_baseline_output'])/'initial_adapter_state.pt'),
               'expected_initial_adapter_state_hash':read(Path(cfg['comparison_baseline_output'])/'initialization_proof.json')['initial_adapter_state_hash']}
    signature_binding=dict(binding)
    parent_key, parent_atomic_torch, parent_atomic_json = training.key, training.atomic_torch, training.atomic_json
    def bound_key(value):
        if isinstance(value, dict) and 'codec_margin_settings' in value and 'negative_policy' in value:
            value = {**value, 'v9_mask_provenance': signature_binding,
                        'negative_train_offset':'train-selected-fixed-map-v1',
                        'hard_negative_map':HARD_NEGATIVE_MAP}
        return parent_key(value)
    training.key = bound_key

    def fresh_adapter(*args, **kwargs):
        # Return the actual original class instance; no extra RNG draws or
        # architecture changes occur. V6 diagnostics used the identical seed,
        # backbone-load order and constructor, and preserved its initial hash.
        adapter = original_adapter(*args, **kwargs)
        if stage in ('train', 'gradients'):
            actual = weight_hash(adapter)
            baseline_path = Path(cfg['comparison_baseline_output'])/'initialization_proof.json'
            baseline = read(baseline_path)['initial_adapter_state_hash']
            proof = {'stage': stage, 'seed': cfg['seed'], 'initial_adapter_state_hash': actual,
                'baseline_initial_adapter_state_hash': baseline, 'equal': actual == baseline,
                'architecture': adapter.configuration(), 'rng_added_by_capture': False,
                'baseline_evidence': str(baseline_path), 'baseline_evidence_sha256': sha(baseline_path),
                'state_hash_scheme': 'v4_verify.weight_hash: sha256 of ordered parameter name UTF-8 then contiguous raw uint8 bytes',
                'capture': 'Original Adapter immediately after constructor, before resume/load/optimizer update',
                'zero_output_projections': all(bool(torch.count_nonzero(value)==0)
                    for value in (adapter.network[-1].weight, adapter.network[-1].bias,
                                  adapter.temporal_network[-1].weight, adapter.temporal_network[-1].bias))}
            if not proof['equal'] or not proof['zero_output_projections']:
                raise AssertionError('Initial Adapter differs from baseline or is not zero-output')
            if stage == 'train':
                state_path = Path(cfg['output'])/'initial_adapter_state.pt'
                parent_atomic_torch(state_path, {'state_dict': adapter.state_dict(),
                    'adapter_config': adapter.configuration(), 'parameter_names': [name for name,_ in adapter.named_parameters()],
                    'state_hash': actual, 'state_hash_scheme': proof['state_hash_scheme'], 'seed': cfg['seed']})
                proof.update(state_file=str(state_path), state_file_sha256=sha(state_path))
            evidence['initialization'] = proof
            binding['initial_adapter_state_hash'] = actual
            save(Path(cfg['output'])/('initialization_proof.json' if stage == 'train' else 'gradient_initialization_proof.json'), proof)
        return adapter
    training.TemporalSemanticFiLM = fresh_adapter
    diagnostics.TemporalSemanticFiLM = fresh_adapter

    def bound_torch(destination, payload):
        if isinstance(payload, dict) and 'adapter' in payload and 'optimizer' in payload:
            payload = {**payload, 'v9_mask_provenance': dict(binding),
                       'config': {k: v for k,v in cfg.items() if not k.startswith('_')},
                       'output_directory': cfg['output'], 'experiment_version': cfg['experiment_version']}
        return parent_atomic_torch(destination, payload)
    def bound_json(destination, payload):
        if isinstance(payload, dict) and Path(destination).name in ('coverage.json', 'validation.json'):
            payload = {**payload, 'v9_mask_provenance': dict(binding)}
            if Path(destination).name=='coverage.json':
                # Preserve per-invocation accounting while reporting the whole
                # fresh V7 transaction across exact V7-only resume operations.
                payload.update(invocation_start_step=payload['start_step'],
                    invocation_new_steps=payload['new_steps'],start_step=0,new_steps=payload['end_step'])
        return parent_atomic_json(destination, payload)
    training.atomic_torch = bound_torch
    training.atomic_json = bound_json
    evidence['trainer_signature_binding'] = signature_binding
    evidence['status'] = 'installed'
    _installed = evidence
    return evidence


def finish(cfg, evidence, status='completed'):
    from emotion_v10_hardnegative.workflow import save,read
    path=Path(cfg['output'])/('runtime_mask_'+evidence['stage']+'.json')
    previous=read(path) if path.is_file() else None
    valid_previous=(previous is not None and previous.get('status')=='completed'
        and previous.get('mask_policy')==cfg['v7_mask_policy']
        and previous.get('source_sha256')==cfg['v9_source_hashes'])
    if status=='completed' and not evidence['summary']['sessions'] and valid_previous:
        # Parent workers have verified exact cached artifacts. Recover a
        # completed child whose orchestrator state commit was interrupted.
        return previous
    evidence['status'] = status
    evidence['summary'] = dict(evidence['summary'])
    if evidence['summary']['forbidden_selected_rows']:
        raise AssertionError('Negative position was selected')
    if status == 'completed' and evidence['stage'] in ('gradients','train','teacher','generate'):
        if not evidence['summary']['sessions']:
            raise AssertionError('Model stage did not use patched sessions')
        if evidence['stage'] in ('gradients', 'train') and not evidence['summary']['gradient_hook_calls']:
            raise AssertionError('No observed gradient-enabled patched hooks')
        if evidence['stage'] in ('gradients','train'):
            counts=evidence['summary']
            if not (counts.get('checkpoint_recomputed_sessions',0)
                    == counts.get('gradient_sessions',0)
                    == counts.get('checkpoint_positions_mask_unchanged_sessions',0)>0):
                raise AssertionError('Every gradient session must replay checkpoint hooks with unchanged mask/positions')
    if status=='failed' and valid_previous:
        path=path.with_name(path.stem+'.failed.json')
    save(path,evidence)
