"""Definition of meta model 'model'."""
from functools import partial
import pyecore.ecore as Ecore
from pyecore.ecore import *


name = 'model'
nsURI = 'http://rl-harness-proxy/1.0'
nsPrefix = 'rlhp'

eClass = EPackage(name=name, nsURI=nsURI, nsPrefix=nsPrefix)

eClassifiers = {}
getEClassifier = partial(Ecore.getEClassifier, searchspace=eClassifiers)


class BaseModelProfile(EObject, metaclass=MetaEClass):

    model_id = EAttribute(eType=EString, unique=True, derived=False, changeable=True, iD=True)
    hf_repo = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    gguf_repo = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    gguf_file = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    quant_format = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    context_limit = EAttribute(eType=EInt, unique=True, derived=False, changeable=True)
    supports_mtp = EAttribute(eType=EBoolean, unique=True, derived=False, changeable=True)

    def __init__(self, *, model_id=None, hf_repo=None, gguf_repo=None, gguf_file=None, quant_format=None, context_limit=None, supports_mtp=None):
        # if kwargs:
        #    raise AttributeError('unexpected arguments: {}'.format(kwargs))

        super().__init__()

        if model_id is not None:
            self.model_id = model_id

        if hf_repo is not None:
            self.hf_repo = hf_repo

        if gguf_repo is not None:
            self.gguf_repo = gguf_repo

        if gguf_file is not None:
            self.gguf_file = gguf_file

        if quant_format is not None:
            self.quant_format = quant_format

        if context_limit is not None:
            self.context_limit = context_limit

        if supports_mtp is not None:
            self.supports_mtp = supports_mtp


class HarnessConfig(EObject, metaclass=MetaEClass):

    harness_id = EAttribute(eType=EString, unique=True, derived=False, changeable=True, iD=True)
    header_or_path_tag = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    outcome_source_type = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    declared_tools_json = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    is_optional = EAttribute(eType=EBoolean, unique=True, derived=False, changeable=True)
    enabled = EAttribute(eType=EBoolean, unique=True, derived=False, changeable=True)

    def __init__(self, *, harness_id=None, header_or_path_tag=None, outcome_source_type=None, declared_tools_json=None, is_optional=None, enabled=None):
        # if kwargs:
        #    raise AttributeError('unexpected arguments: {}'.format(kwargs))

        super().__init__()

        if harness_id is not None:
            self.harness_id = harness_id

        if header_or_path_tag is not None:
            self.header_or_path_tag = header_or_path_tag

        if outcome_source_type is not None:
            self.outcome_source_type = outcome_source_type

        if declared_tools_json is not None:
            self.declared_tools_json = declared_tools_json

        if is_optional is not None:
            self.is_optional = is_optional

        if enabled is not None:
            self.enabled = enabled


class OracleModelPolicy(EObject, metaclass=MetaEClass):

    oracle_model_id = EAttribute(eType=EString, unique=True,
                                 derived=False, changeable=True, iD=True)
    provider_name = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    allows_output_training = EAttribute(eType=EBoolean, unique=True, derived=False, changeable=True)
    notes = EAttribute(eType=EString, unique=True, derived=False, changeable=True)

    def __init__(self, *, oracle_model_id=None, provider_name=None, allows_output_training=None, notes=None):
        # if kwargs:
        #    raise AttributeError('unexpected arguments: {}'.format(kwargs))

        super().__init__()

        if oracle_model_id is not None:
            self.oracle_model_id = oracle_model_id

        if provider_name is not None:
            self.provider_name = provider_name

        if allows_output_training is not None:
            self.allows_output_training = allows_output_training

        if notes is not None:
            self.notes = notes


class AdapterBucket(EObject, metaclass=MetaEClass):

    bucket_id = EAttribute(eType=EString, unique=True, derived=False, changeable=True, iD=True)
    bucket_name = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    status = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    current_peft_path = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    current_gguf_path = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    parity_score = EAttribute(eType=EBigDecimal, unique=True, derived=False, changeable=True)
    parity_thresh = EAttribute(eType=EBigDecimal, unique=True, derived=False, changeable=True)
    regression_margin = EAttribute(eType=EBigDecimal, unique=True, derived=False, changeable=True)
    updated_at = EAttribute(eType=EDate, unique=True, derived=False, changeable=True)
    harness = EReference(ordered=True, unique=True, containment=False, derived=False)
    base_model = EReference(ordered=True, unique=True, containment=False, derived=False)
    oracle_model = EReference(ordered=True, unique=True, containment=False, derived=False)

    def __init__(self, *, bucket_id=None, bucket_name=None, status=None, current_peft_path=None, current_gguf_path=None, parity_score=None, parity_thresh=None, regression_margin=None, updated_at=None, harness=None, base_model=None, oracle_model=None):
        # if kwargs:
        #    raise AttributeError('unexpected arguments: {}'.format(kwargs))

        super().__init__()

        if bucket_id is not None:
            self.bucket_id = bucket_id

        if bucket_name is not None:
            self.bucket_name = bucket_name

        if status is not None:
            self.status = status

        if current_peft_path is not None:
            self.current_peft_path = current_peft_path

        if current_gguf_path is not None:
            self.current_gguf_path = current_gguf_path

        if parity_score is not None:
            self.parity_score = parity_score

        if parity_thresh is not None:
            self.parity_thresh = parity_thresh

        if regression_margin is not None:
            self.regression_margin = regression_margin

        if updated_at is not None:
            self.updated_at = updated_at

        if harness is not None:
            self.harness = harness

        if base_model is not None:
            self.base_model = base_model

        if oracle_model is not None:
            self.oracle_model = oracle_model


class Trajectory(EObject, metaclass=MetaEClass):

    id = EAttribute(eType=ELong, unique=True, derived=False, changeable=True, iD=True)
    session_id = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    provider = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    model_used = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    messages_json = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    response_json = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    tokens_in = EAttribute(eType=EInt, unique=True, derived=False, changeable=True)
    tokens_out = EAttribute(eType=EInt, unique=True, derived=False, changeable=True)
    cost_usd = EAttribute(eType=EBigDecimal, unique=True, derived=False, changeable=True)
    is_streamed = EAttribute(eType=EBoolean, unique=True, derived=False, changeable=True)
    tool_valid = EAttribute(eType=EBoolean, unique=True, derived=False, changeable=True)
    terms_eligible = EAttribute(eType=EBoolean, unique=True, derived=False, changeable=True)
    verified_win = EAttribute(eType=EIntegerObject, unique=True, derived=False, changeable=True)
    trained_on = EAttribute(eType=EBoolean, unique=True, derived=False, changeable=True)
    is_held_out = EAttribute(eType=EBoolean, unique=True, derived=False, changeable=True)
    created_at = EAttribute(eType=EDate, unique=True, derived=False, changeable=True)
    harness = EReference(ordered=True, unique=True, containment=False, derived=False)
    bucket = EReference(ordered=True, unique=True, containment=False, derived=False)

    def __init__(self, *, id=None, session_id=None, provider=None, model_used=None, messages_json=None, response_json=None, tokens_in=None, tokens_out=None, cost_usd=None, is_streamed=None, tool_valid=None, terms_eligible=None, verified_win=None, trained_on=None, is_held_out=None, created_at=None, harness=None, bucket=None):
        # if kwargs:
        #    raise AttributeError('unexpected arguments: {}'.format(kwargs))

        super().__init__()

        if id is not None:
            self.id = id

        if session_id is not None:
            self.session_id = session_id

        if provider is not None:
            self.provider = provider

        if model_used is not None:
            self.model_used = model_used

        if messages_json is not None:
            self.messages_json = messages_json

        if response_json is not None:
            self.response_json = response_json

        if tokens_in is not None:
            self.tokens_in = tokens_in

        if tokens_out is not None:
            self.tokens_out = tokens_out

        if cost_usd is not None:
            self.cost_usd = cost_usd

        if is_streamed is not None:
            self.is_streamed = is_streamed

        if tool_valid is not None:
            self.tool_valid = tool_valid

        if terms_eligible is not None:
            self.terms_eligible = terms_eligible

        if verified_win is not None:
            self.verified_win = verified_win

        if trained_on is not None:
            self.trained_on = trained_on

        if is_held_out is not None:
            self.is_held_out = is_held_out

        if created_at is not None:
            self.created_at = created_at

        if harness is not None:
            self.harness = harness

        if bucket is not None:
            self.bucket = bucket


class EvalSliceItem(EObject, metaclass=MetaEClass):

    id = EAttribute(eType=ELong, unique=True, derived=False, changeable=True, iD=True)
    oracle_outcome = EAttribute(eType=EInt, unique=True, derived=False, changeable=True)
    declared_schema_hash = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    pinned_at = EAttribute(eType=EDate, unique=True, derived=False, changeable=True)
    bucket = EReference(ordered=True, unique=True, containment=False, derived=False)
    trajectory = EReference(ordered=True, unique=True, containment=False, derived=False)

    def __init__(self, *, id=None, oracle_outcome=None, declared_schema_hash=None, pinned_at=None, bucket=None, trajectory=None):
        # if kwargs:
        #    raise AttributeError('unexpected arguments: {}'.format(kwargs))

        super().__init__()

        if id is not None:
            self.id = id

        if oracle_outcome is not None:
            self.oracle_outcome = oracle_outcome

        if declared_schema_hash is not None:
            self.declared_schema_hash = declared_schema_hash

        if pinned_at is not None:
            self.pinned_at = pinned_at

        if bucket is not None:
            self.bucket = bucket

        if trajectory is not None:
            self.trajectory = trajectory


class ConsolidationRun(EObject, metaclass=MetaEClass):

    run_id = EAttribute(eType=ELong, unique=True, derived=False, changeable=True, iD=True)
    status = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    new_rows_count = EAttribute(eType=EInt, unique=True, derived=False, changeable=True)
    replay_rows_count = EAttribute(eType=EInt, unique=True, derived=False, changeable=True)
    kl_beta = EAttribute(eType=EBigDecimal, unique=True, derived=False, changeable=True)
    candidate_peft_path = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    candidate_gguf_path = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    eval_parity_score = EAttribute(eType=EBigDecimal, unique=True, derived=False, changeable=True)
    error_message = EAttribute(eType=EString, unique=True, derived=False, changeable=True)
    started_at = EAttribute(eType=EDate, unique=True, derived=False, changeable=True)
    finished_at = EAttribute(eType=EDate, unique=True, derived=False, changeable=True)
    bucket = EReference(ordered=True, unique=True, containment=False, derived=False)

    def __init__(self, *, run_id=None, status=None, new_rows_count=None, replay_rows_count=None, kl_beta=None, candidate_peft_path=None, candidate_gguf_path=None, eval_parity_score=None, error_message=None, started_at=None, finished_at=None, bucket=None):
        # if kwargs:
        #    raise AttributeError('unexpected arguments: {}'.format(kwargs))

        super().__init__()

        if run_id is not None:
            self.run_id = run_id

        if status is not None:
            self.status = status

        if new_rows_count is not None:
            self.new_rows_count = new_rows_count

        if replay_rows_count is not None:
            self.replay_rows_count = replay_rows_count

        if kl_beta is not None:
            self.kl_beta = kl_beta

        if candidate_peft_path is not None:
            self.candidate_peft_path = candidate_peft_path

        if candidate_gguf_path is not None:
            self.candidate_gguf_path = candidate_gguf_path

        if eval_parity_score is not None:
            self.eval_parity_score = eval_parity_score

        if error_message is not None:
            self.error_message = error_message

        if started_at is not None:
            self.started_at = started_at

        if finished_at is not None:
            self.finished_at = finished_at

        if bucket is not None:
            self.bucket = bucket
