"""Regress loading a module-prefix-stripped checkpoint into a DDP-wrapped model.

The historical strict=False load silently matched no keys, leaving the last
in-memory model rather than the best checkpoint. This test fails before the fix.
Run from the package root using single-process gloo (no GPU required):
  PYTHONPATH=. python -B tests/test_ddp_ckpt_reload.py"""
import os
import unittest

import torch
import torch.distributed as dist
import torch.nn as nn


class TestDdpCkptReload(unittest.TestCase):
    def test_reload_into_ddp_wrapped_model(self):
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "31998")
        if not dist.is_initialized():
            dist.init_process_group("gloo", rank=0, world_size=1)
        try:
            ddp = torch.nn.parallel.DistributedDataParallel(nn.Linear(4, 2))
            
            ckpt_sd = {k: v.clone() for k, v in ddp.state_dict().items()}
            
            stripped = {k[7:] if k.startswith("module.") else k: v
                        for k, v in ckpt_sd.items()}
            
            with torch.no_grad():
                ddp.module.weight.fill_(7.0)
            
            target = (ddp.module if isinstance(
                ddp, torch.nn.parallel.DistributedDataParallel) else ddp)
            target.load_state_dict(stripped, strict=False)
            for k, v in ddp.module.state_dict().items():
                self.assertTrue(torch.equal(v, ckpt_sd[f"module.{k}"]),
                                f"module.{k} was not loaded correctly (silent no-op)")
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
