#!/usr/bin/env python3
"""Offline bus preparation, no torque enable and no motion requests."""
import argparse, json, time, math, sys, os, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gripper_peer import *
from dynamixel_sdk import PortHandler,PacketHandler
p=argparse.ArgumentParser()
p.add_argument('--prepare',action='store_true')
p.add_argument('--measured-gap-mm',type=float)
p.add_argument('--velocity-profile',action='store_true',help='explicitly clear time-profile bit, preserving direction')
a=p.parse_args()
port_name='/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_AB0KOPW9-if00-port0'
assert os.path.exists(port_name),'USB NOT FOUND'
assert subprocess.run(['fuser',port_name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==1,'STOP ALL SERIAL OWNERS FIRST'
seed=ROOT/'diagnostics/peer_preflight.json'; seed.unlink(missing_ok=True)
port=PortHandler(port_name); packet=PacketHandler(2.0)
assert port.openPort()
def read(i,addr,size):
    value,comm,err=getattr(packet,f'read{size}ByteTxRx')(port,i,addr)
    assert comm==0 and err==0,(i,addr,comm,err)
    return value
def write(i,addr,size,value):
    assert read(i,64,1)==0,'TORQUE MUST BE OFF'
    comm,err=getattr(packet,f'write{size}ByteTxRx')(port,i,addr,value)
    print(f'WRITE ID={i} ADDR={addr} TARGET={value} COMM={comm} ERR={err}', flush=True)
    assert comm == 0, (i, addr, 'COMM ERROR', comm)
    assert err == 0, (i, addr, 'DEVICE ERROR', err)
    actual = read(i, addr, size)
    print(f'READBACK ID={i} ADDR={addr} ACTUAL={actual}', flush=True)
    tolerance = 1 if addr == 116 and size == 4 else 0
    assert abs(actual - value) <= tolerance, (
        i, addr, 'READBACK MISMATCH', value, actual
    )
try:
    assert port.setBaudRate(1000000)
    rows={i:{'raw':read(i,132,4),'torque':read(i,64,1),'fault':read(i,70,1),'drive':read(i,10,1),'mode':read(i,11,1),'goal':read(i,116,4)} for i in range(11,16)}
    print(json.dumps(rows,indent=2)); print('PEER PREDICTED GAP MM =',width_mm(rows[15]['raw']))
    print('GOAL CURRENT / PROFILE =',read(15,102,2),read(15,112,4),read(15,108,4))
    if not a.prepare: print('READ ONLY; NO MOTION REQUESTS'); sys.exit(0)
    assert a.measured_gap_mm is not None and abs(a.measured_gap_mm-width_mm(rows[15]['raw']))<=3,'PHYSICAL GAP DOES NOT MATCH PEER CALIBRATION'
    assert input('Confirm same gripper calibration (0mm/1425, 60mm/2928), arm mechanically supported, all torque off and workspace clear. Type PREPARE: ')=='PREPARE'
    for i,row in rows.items():
        assert row['torque']==0 and row['fault']==0 and row['mode']==(5 if i==15 else 3),(i,row)
        if i!=15:
            assert row['drive']==0,(i,row)
            lo,hi=[(-math.pi,math.pi),(-1.5,1.5),(-1.5,1.4),(-1.7,1.97)][i-11]
            assert lo<(row['raw']-2048)*2*math.pi/4096<hi
    assert RAW_MIN<=rows[15]['raw']<=RAW_MAX
    assert read(15,38,2)>=GOAL_CURRENT
    mode=rows[15]['drive']
    assert not (mode&4) or a.velocity_profile,'Time-based profile active; use explicit --velocity-profile only after verifying hardware'
    time.sleep(.5)
    for i,row in rows.items(): assert abs(read(i,132,4)-row['raw'])<=3 and read(i,64,1)==0,'UNSTABLE SUPPORT'
    backup=ROOT/'diagnostics'/f'bus_before_{time.time_ns()}.json'
    backup.write_text(json.dumps({'rows':rows,'gripper_current':read(15,102,2),'gripper_velocity':read(15,112,4),'gripper_acceleration':read(15,108,4),'gripper_watchdog':read(15,98,1)},indent=2))
    if mode&4: write(15,10,1,mode&~4)
    # Limit values are not changed; recover a faulted watchdog only while torque off.
    if read(15,98,1)==255: write(15,98,1,0)
    write(15,102,2,GOAL_CURRENT); write(15,112,4,PROFILE_V); write(15,108,4,PROFILE_A)
    for i,row in rows.items():
        raw=read(i,132,4); assert abs(raw-row['raw'])<=3
        write(i,116,4,raw)
    for i,row in rows.items():
        assert read(i,64,1)==0 and read(i,70,1)==0
        assert abs(read(i,132,4)-read(i,116,4))<=3
    seed.write_text(json.dumps({'created':time.time(),'backup':str(backup),'drive_mode':read(15,10,1),'measured_gap_mm':a.measured_gap_mm}))
    print('PEER PREFLIGHT PASS; TORQUE ENABLE REQUESTS = 0; MOTION REQUESTS = 0')
finally: port.closePort()
