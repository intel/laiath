# ISA gate for gate_up dumps: numGRF, spill, call, null drains, dpas, RA type, bank conflicts
import sys,re,glob,os
for f in sorted(glob.glob(os.path.join(sys.argv[1],'VC_asm*gate_up*.asm'))):
    L=open(f).read().split('\n')
    hdr='\n'.join(L[:40])
    grf=re.search(r'numGRF=(\d+)',hdr); grf=grf.group(1) if grf else '?'
    ra=re.search(r'//\.RA type\s+(\S+)',hdr); ra=ra.group(1) if ra else '?'
    bc=[l for l in L if '.BankConflicts' in l]; bc=bc[0].split(':')[-1].strip() if bc else '?'
    spill=' '.join(l.strip('/. ') for l in L[:40] if 'spill' in l.lower())
    body=[l for l in L if l and not l.startswith('//') and not l.startswith('.')]
    def cnt(p): return sum(1 for l in body if re.search(p,l))
    name=re.search(r'launch_gate_up_kq_(v3p?)I(.*?)EEEN4sycl',f)
    print(name.group(1) if name else '?', (name.group(2)[:44] if name else f[-60:]), 'grf',grf,'call',cnt(r'\bcall\b'),
          'nulldrain',cnt(r'sync\.all(wr|rd)\s+null'),'dpas',cnt(r'\bdpas'),'lines',len(body),'RA',ra,'BC',bc,'|',spill)
