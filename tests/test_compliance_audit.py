from __future__ import annotations
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def test_compliance_audit_maps_every_person1_requirement_to_existing_evidence():
    from importlib.util import spec_from_file_location,module_from_spec
    path=ROOT/"scripts"/"compliance_audit.py"
    spec=spec_from_file_location("compliance_audit",path)
    module=module_from_spec(spec);spec.loader.exec_module(module)
    assert len(module.REQUIREMENTS)>=18
    assert all((ROOT/relative).is_file() for relative,_ in module.REQUIREMENTS.values())
    assert len(module.REAL_DATA_PENDING)>=6
