"""Byte-level regression for the application's bounded FSDP2 model writer."""
from pathlib import Path
import tempfile
import unittest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, Shard
from safetensors.torch import load_file
from ktrl.workers.engine.fsdp.actor.bounded_model_save import save_bounded_model


def _worker(rank, directory):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://'+directory+'/rendezvous', rank=rank, world_size=2)
    try:
        mesh=init_device_mesh('cpu',(2,))
        model=torch.nn.Module()
        original=torch.arange(35,dtype=torch.float32).view(7,5)/17
        model.register_parameter('weight',torch.nn.Parameter(distribute_tensor(original,mesh,[Shard(0)])))
        model.register_parameter('bias',torch.nn.Parameter(torch.tensor([1,2,3],dtype=torch.bfloat16)))
        model.register_buffer('counter',torch.tensor(43,dtype=torch.int64))
        report=save_bounded_model(model,Path(directory)/'output',rank_chunk_bytes=32)
        if rank==0:
            loaded=load_file(str(Path(directory)/'output/model.safetensors'))
            assert torch.equal(loaded['weight'],original)
            assert torch.equal(loaded['bias'],model.bias)
            assert torch.equal(loaded['counter'],model.counter)
            assert loaded['weight'].dtype==torch.float32
            assert loaded['bias'].dtype==torch.bfloat16
            assert report['bytes']==154
    finally:
        dist.destroy_process_group()


class BoundedModelSaveTests(unittest.TestCase):
    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(),'Gloo is required')
    def test_uneven_shards_replicas_and_scalar_buffers(self):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_worker,args=(directory,),nprocs=2,join=True)


if __name__=='__main__':
    unittest.main()
