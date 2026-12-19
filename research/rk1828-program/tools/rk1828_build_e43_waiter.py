"""Build a fully self-contained fixed E43 waiter model from own RV32 assembly.

Offline only: FP16 Conv+Relu 8->16/k3s1p1/20x14, 9216-byte I/O buffers,
46592-byte workspace. Assembly must implement the admitted CODE/SCRATCH ABI.
"""
from pathlib import Path
import argparse,json,shutil,struct
import rk1828_pipeline as p
from rk1828_roundtrip import CODE,SCRATCH,assemble


def build(assembly,weight,out_dir):
 assembly=Path(assembly);weight=Path(weight);out_dir=Path(out_dir)
 if out_dir.exists() and any(out_dir.iterdir()):raise ValueError('output directory must be absent or empty')
 if weight.stat().st_size!=10240:raise ValueError('fixed E43 packed weight block must be 10240 bytes')
 program,symbols=assemble(assembly.read_text())
 if symbols.get('_prog')!=CODE or CODE+len(program)>=SCRATCH:raise ValueError('unsupported program coordinates or size')
 command_size=p.container.align_up(SCRATCH-16+440,512);command=bytearray(command_size)
 for offset,value in [(0,p.container.NNRV_MAGIC),(4,2),(8,CODE-16),(0x14,1),(0x18,0x60),(0x60,p.container.DMXE_MAGIC),(0xe0,1),(0xe4,1)]:struct.pack_into('<I',command,offset,value)
 command[CODE-16:CODE-16+len(program)]=program
 geometry=p.container.geometry_metadata(20,14,8,16);geometry['input_bytes']=geometry['output_bytes']=9216
 model,layout=p.container.make_container(p.container.build_header(geometry),p.container.build_submodel(geometry,command_size,46592,10240),bytes(command))
 mailbox=p.container.effective_mailbox_check(model,p.container.top_layout_parse(model));assert mailbox['a6_runtime_value']==16
 out_dir.mkdir(parents=True,exist_ok=True);(out_dir/'model.rknn').write_bytes(model);shutil.copyfile(weight,out_dir/'model.weight')
 report=dict(schema='rk1828-e43-waiter-build/v1',model=p.pin(out_dir/'model.rknn'),weight=p.pin(out_dir/'model.weight'),assembly=p.pin(assembly),packed_weight_source=p.pin(weight),builder=p.pin(__file__),command_bytes=command_size,code_runtime=CODE,scratch_runtime=SCRATCH,program_bytes=len(program),symbols=symbols,geometry=geometry,effective_mailbox=mailbox,vendor_command_image_used=False,device_calls=0)
 (out_dir/'build.json').write_text(json.dumps(report,indent=2)+'\n');return report


def main():
 ap=argparse.ArgumentParser(description=__doc__)
 for name in ['assembly','weight','out-dir']:ap.add_argument('--'+name,type=Path,required=True)
 a=ap.parse_args();r=build(a.assembly,a.weight,a.out_dir);print(json.dumps(dict(status='BUILT_OFFLINE',model=r['model'],command_bytes=r['command_bytes'],device_calls=0)))


if __name__=='__main__':main()
