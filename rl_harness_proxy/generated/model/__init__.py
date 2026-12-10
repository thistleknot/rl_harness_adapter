
from .model import getEClassifier, eClassifiers
from .model import name, nsURI, nsPrefix, eClass
from .model import BaseModelProfile, HarnessConfig, OracleModelPolicy, AdapterBucket, Trajectory, EvalSliceItem, ConsolidationRun


from . import model

__all__ = ['BaseModelProfile', 'HarnessConfig', 'OracleModelPolicy',
           'AdapterBucket', 'Trajectory', 'EvalSliceItem', 'ConsolidationRun']

eSubpackages = []
eSuperPackage = None
model.eSubpackages = eSubpackages
model.eSuperPackage = eSuperPackage

AdapterBucket.harness.eType = HarnessConfig
AdapterBucket.base_model.eType = BaseModelProfile
AdapterBucket.oracle_model.eType = OracleModelPolicy
Trajectory.harness.eType = HarnessConfig
Trajectory.bucket.eType = AdapterBucket
EvalSliceItem.bucket.eType = AdapterBucket
EvalSliceItem.trajectory.eType = Trajectory
ConsolidationRun.bucket.eType = AdapterBucket

otherClassifiers = []

for classif in otherClassifiers:
    eClassifiers[classif.name] = classif
    classif.ePackage = eClass

for classif in eClassifiers.values():
    eClass.eClassifiers.append(classif.eClass)

for subpack in eSubpackages:
    eClass.eSubpackages.append(subpack.eClass)
