"""Episode selection, live alignment and explicit replay workflow."""
import argparse
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
from PIL import Image,ImageTk,ImageDraw,ImageOps
from .config import load_config
from .controller import Controller
from .mock import MockBackend
from .terminal import SpaceListener

CAMERA_LABELS = {'front': '前方（head）', 'left': '左侧', 'right': '右侧'}

LABELS={'alignment':'对齐现场：通过主臂调整姿态、摆放物体', 'moving_start':'缓慢移动到起点（夹爪保持）',
 'await_gripper':'已到起点：请确认调整夹爪至记录开度', 'moving_gripper':'调整夹爪至记录开度',
 'ready':'准备就绪：点击开始回放', 'playing':'正在回放，空格停止', 'paused':'已暂停：请选择继续、重新准备或退出',
 'complete':'回放完成，末帧已到位', 'fault':'控制故障：重新准备前请检查现场'}

class ReplayApp:
    def __init__(self,root,config,dataset,demo=False):
        self.root=root;self.config=config;self.demo=demo;self.records=[];self.selected=None
        self.events=queue.Queue();self.photos=[];self.busy=False;self.last_state=None;self.generation=0;self.closing=False;self.image_cache={};self.device_lock=threading.Lock()
        self.backend=MockBackend() if demo else self._real_backend(config)
        self.controller=Controller(self.backend,hold_verified=config.get('hold_verified',False))
        root.title('ALOHA PiperX · 从臂轨迹回放'+(' · 模拟设备' if demo else ''))
        root.geometry('1250x880');root.protocol('WM_DELETE_WINDOW',self.close)
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('.', font=('TkDefaultFont', 11), background='#f1f5f9', foreground='#172238')
        style.configure('Guide.TLabelframe', background='#ffffff', bordercolor='#c9d6e5')
        style.configure('Guide.TLabelframe.Label', foreground='#1e4874', font=('TkDefaultFont', 11, 'bold'))
        style.configure('Guide.TFrame', background='#ffffff')
        style.configure('Guide.TLabel', background='#ffffff', foreground='#172238')
        style.configure('Stage.TLabel', background='#ffffff', foreground='#143b63',
                        font=('TkDefaultFont', 19, 'bold'))
        style.configure('Status.TLabel', background='#ffffff', foreground='#245986')
        style.configure('Workflow.TButton', background='#205b92', foreground='#ffffff',
                        font=('TkDefaultFont', 11, 'bold'), padding=(14, 9))
        style.map('Workflow.TButton', background=[('disabled', '#e0e8f0'), ('active', '#174b7b')],
                  foreground=[('disabled', '#495a6f')])
        guide = ttk.LabelFrame(root, text='回放操作', padding=15, style='Guide.TLabelframe')
        guide.pack(fill='x', padx=10, pady=8)
        self.stage = tk.StringVar()
        self.hint = tk.StringVar()
        self.selection = tk.StringVar(value='尚未选择轨迹')
        self.status = tk.StringVar(value='正在读取数据…')
        ttk.Label(guide, textvariable=self.stage, style='Stage.TLabel').pack(anchor='w')
        self.step_hint = ttk.Label(guide, textvariable=self.hint, style='Guide.TLabel', wraplength=1050)
        self.step_hint.pack(anchor='w', pady=(4, 10))
        guide.bind('<Configure>', lambda event: self.step_hint.configure(wraplength=max(200, event.width-36)))
        actions = ttk.Frame(guide, style='Guide.TFrame')
        actions.pack(fill='x')
        self.alignment_window = None
        self.alignment_button = ttk.Button(actions, text='打开 head 大图对齐',
                                           command=self.open_alignment, style='Workflow.TButton')
        self.primary = ttk.Button(actions, width=24, style='Workflow.TButton')
        self.primary.pack(side='left')
        self.restart = ttk.Button(actions, text='重新准备', command=self.reset)
        self.restart.pack(side='left', padx=8)
        ttk.Button(actions, text='退出', command=self.close).pack(side='right')
        ttk.Label(guide, textvariable=self.selection, style='Guide.TLabel', wraplength=1050).pack(anchor='w', pady=(6, 0))
        ttk.Label(guide, textvariable=self.status, style='Status.TLabel', wraplength=1050).pack(anchor='w')

        controls = ttk.Frame(root)
        controls.pack(fill='x', padx=10)
        self.speed = tk.DoubleVar(value=1)
        self.fps = tk.StringVar(value='')
        ttk.Label(controls, text='回放倍率').pack(side='left')
        ttk.Spinbox(controls, from_=.1, to=2, increment=.1, textvariable=self.speed, width=6).pack(side='left')
        ttk.Label(controls, text='缺少时间戳时填写采集 Hz').pack(side='left', padx=(10, 0))
        ttk.Entry(controls, textvariable=self.fps, width=7).pack(side='left')
        self.camera_button = ttk.Button(controls, text='重试相机', command=self.start_cameras)
        self.camera_button.pack(side='left', padx=8)
        self.alpha = tk.DoubleVar(value=.5)
        ttk.Label(controls, text='实时画面').pack(side='left')
        ttk.Scale(controls, from_=0, to=1, variable=self.alpha, length=140).pack(side='left')
        ttk.Label(controls, text='记录首帧').pack(side='left')
        self.canvas = tk.Canvas(root, height=225)
        self.gallery_heading = ttk.Label(root, text='轨迹列表 · 每条展示三路首帧与尾帧')
        self.gallery_heading.pack(anchor='w', padx=10)
        self.gallery=tk.Canvas(root, background='#f1f5f9', highlightthickness=0);self.gallery.pack(side='left',fill='both',expand=True)
        scroll=ttk.Scrollbar(root,orient='vertical',command=self.gallery.yview);scroll.pack(side='right',fill='y')
        self.gallery.configure(yscrollcommand=scroll.set)
        self.cards=ttk.Frame(self.gallery);self.gallery.create_window((0,0),window=self.cards,anchor='nw')
        self.cards.bind('<Configure>',lambda e:self.gallery.configure(scrollregion=self.gallery.bbox('all')))
        root.bind_all('<space>',self._space)
        self.listener=SpaceListener(lambda:self.events.put(('pause',None)));self.listener.start()
        if demo and not dataset:self._demo_record()
        else:self.worker(lambda:self.helper('scan',dataset),'catalog')
        self.refresh_workflow()
        root.after(50,self.tick)
    def _real_backend(self,config):
        from .ros_backend import RosBackend
        return RosBackend(config)
    def helper(self,*args):
        proc=subprocess.run([self.config['data_python'],'-m','aloha_piperx.episode',*map(str,args)],capture_output=True,text=True)
        if proc.returncode:raise RuntimeError(proc.stderr.strip())
        return json.loads(proc.stdout)
    def worker(self,fn,event):
        if self.busy or self.closing:return
        generation=self.generation
        self.busy=True
        self.pending=event
        self.refresh_workflow()
        def run():
            try:self.events.put((event,(generation,fn())))
            except Exception as exc:self.events.put(('error',(generation,str(exc))))
        threading.Thread(target=run,daemon=True).start()
    def _demo_record(self):
        self.records=[dict(name='模拟轨迹（非相机画面）',path=None,count=90,times=[i/30 for i in range(90)],
             positions=[[.03*i/89]*6+[.01]+[-.03*i/89]*6+[.02] for i in range(90)],cameras={},timing_source='模拟30Hz')]
        self.render_catalog()
    def render_catalog(self):
        for child in self.cards.winfo_children():child.destroy()
        self.photos=[]
        for record in self.records:
            card=ttk.Frame(self.cards,padding=6);card.pack(fill='x')
            duration=record['times'][-1] if record['times'] else None
            label = Path(record['path']).parent if record.get('path') else None
            label = '/'.join(label.parts[-2:]) if label else record['name']
            text=f"{label} · {record['count']}帧 · "+(f'{duration:.2f}秒' if duration is not None else '需指定采集频率')
            header = ttk.Frame(card)
            header.pack(fill='x', pady=(4, 6))
            ttk.Button(header, text='选择这条轨迹', style='Workflow.TButton',
                       command=lambda r=record: self.select(r)).pack(side='left', padx=(0, 12))
            ttk.Label(header, text=text).pack(side='left')
            row=ttk.Frame(card);row.pack()
            for index in (0,1):
                for camera in ('front','left','right'):
                    image=ImageOps.contain(self.record_image(record,camera,index), (118,76))
                    photo=ImageTk.PhotoImage(image);self.photos.append(photo)
                    ttk.Label(row,image=photo,text=f'{camera} '+('首帧' if index==0 else '尾帧'),compound='top').pack(side='left',padx=2)
        self.status.set(f'找到 {len(self.records)} 条轨迹' if self.records else '此目录没有可用轨迹，请检查终端中的数据读取错误。')
        self.refresh_workflow()
    def record_image(self,record,camera,index):
        key=(record.get('path'),camera,index)
        if key in self.image_cache:return self.image_cache[key]
        paths=record.get('cameras',{}).get(camera)
        if paths:
            try:
                with Image.open(paths[index]) as im:image=im.convert('RGB')
                self.image_cache[key]=image
                return image
            except Exception as exc:raise ValueError('预览图损坏：'+paths[index]) from exc
        image=Image.new('RGB',(360,200),(35,60,85));ImageDraw.Draw(image).text((20,70),'SIMULATION / '+camera,fill='white');return image
    def select(self,record):
        if self.busy or self.controller.state not in ('alignment','complete','fault'):
            self.status.set('请先停止并重新准备，再选择轨迹');return
        self.generation+=1
        self.controller.reset();self.selected=record
        label = str(Path(record['path']).parent) if record.get('path') else record['name']
        self.selection.set('已选轨迹 · ' + label)
        self.status.set('')
        self.refresh_workflow()
        if not self.demo:
            self.start_cameras()

    def refresh_workflow(self):
        state = self.controller.state
        workflow = (state, self.selected is not None, self.pending if self.busy else None)
        if workflow == getattr(self, '_workflow', None):
            return
        self._workflow = workflow
        title, hint, label, action = {
            'moving_start': ('3 / 5  移动到起点', '正在移动，夹爪保持当前开度。需要停止时按空格。', '暂停 [空格]', self.pause),
            'await_gripper': ('4 / 5  确认夹爪', '已到起点。点下方按钮查看记录开度，确认后才调整夹爪。', '确认夹爪开度', self.gripper),
            'moving_gripper': ('4 / 5  调整夹爪', '等待夹爪到位。需要停止时按空格。', '暂停 [空格]', self.pause),
            'ready': ('5 / 5  开始回放', '夹爪已到位。点击开始，回放中可按空格暂停。', '开始回放', lambda: self.act(self.controller.play)),
            'playing': ('5 / 5  正在回放', '在此窗口或启动终端按空格，或者点击下方按钮。', '暂停 [空格]', self.pause),
            'paused': ('回放已暂停', '可以继续刚才的动作、重新准备或退出。', '继续回放', lambda: self.act(self.controller.resume)),
            'complete': ('回放完成', '末帧已到位。可在下方另选轨迹，或重新准备当前轨迹。', '重新准备', self.reset),
            'fault': ('回放中断', '查看下方错误，检查现场后点击重新准备。', '重新准备', self.reset),
        }.get(state, ('1 / 5  选择轨迹', '查看下方首尾帧预览，点击预览图上方的「选择这条轨迹」。', '请先选择轨迹', None))

        if state == 'alignment' and self.selected is not None:
            title = '2 / 5  对齐现场'
            hint = ('点「打开 head 大图对齐」，拖动透明度滑块。使用主臂调整姿态并摆好物体。'
                    '相机会自动准备。如果没收到画面，可点「重试相机」。对齐后点下方按钮，按弹窗提示确认。')
            if self.demo:
                hint = '点「打开 head 大图对齐」查看叠加效果，返回后点「对齐完成，准备回放」体验模拟流程。'
            label, action = '对齐完成，准备回放', self.prepare
            if not self.demo and not self.config.get('hold_verified', False):
                hint += '\n当前配置尚未验证原位保持，可对齐和预览。完成现场验证后才能开始真实回放。'
                label, action = '等待保持验证', None
        if self.busy:
            if self.pending == 'prepared':
                title = '3 / 5  正在准备驱动'
                hint = '正在校验轨迹并等待左右驱动就绪。就绪后开始去起点，按空格可取消本次准备。'
                label, action = '取消准备 [空格]', self.pause
            else:
                title, hint = (('1 / 5  正在读取轨迹', '等待下方显示首尾帧预览。')
                               if self.pending == 'catalog' else
                               ('2 / 5  正在准备相机', '正在检查并等待三路实时画面。'))
                label, action = '请稍候', None
        self.stage.set(title)
        self.hint.set(hint)
        self.primary.configure(text=label, command=action or (lambda: None),
                               state='normal' if action else 'disabled')
        self.restart.configure(state='normal' if state in ('paused', 'ready', 'await_gripper') and not self.busy else 'disabled')
        camera_available = self.selected is not None and state == 'alignment' and not self.busy and not self.demo
        self.camera_button.configure(state='normal' if camera_available else 'disabled')
        can_align = self.selected is not None and state == 'alignment'
        if can_align:
            self.alignment_button.pack(side='left', before=self.primary, padx=(0, 8))
            self.canvas.pack(fill='x', padx=8, before=self.gallery_heading)
        else:
            self.alignment_button.pack_forget()
        if state != 'alignment':
            self.close_alignment()

    def start_cameras(self):
        if self.demo:
            return
        self.status.set('')
        cameras = self.config['camera_topics']
        try:
            sizes = {self.record_image(self.selected, name, 0).size for name in cameras}
        except (OSError, ValueError) as exc:
            self.status.set(str(exc))
            return
        profile = (*next(iter(sizes)), 30) if len(sizes) == 1 else None

        def start():
            with self.device_lock:
                if self.closing:
                    return
                self.backend.prepare_devices(arms=False, camera_profile=profile)
            deadline = time.monotonic() + 15
            while not self.closing:
                images = self.backend.get_images()
                now = time.monotonic()
                waiting = [name for name in cameras if name not in images or now - images[name][1] >= 1]
                if not waiting:
                    return
                if now >= deadline:
                    labels = {'front': '前方', 'left': '左侧', 'right': '右侧'}
                    missing = '、'.join(labels.get(name, name) for name in waiting)
                    raise RuntimeError(f'15 秒内未收到实时画面：{missing}。请检查相机连接及启动日志，再点「重试相机」。')
                time.sleep(.1)

        self.worker(start, 'cameras')
    def prepare(self):
        if self.selected is None or self.busy:return
        if self.controller.state!='alignment':self.status.set('请先点击重新准备');return
        if not self.demo and not self.config.get('hold_verified',False):
            self.status.set('真实保持能力尚未验证：请先运行 hold_check，完成现场验证后设置 hold_verified；可使用 --demo 验证流程');return
        text='请拔掉主臂航插线，确认从臂电源和运动路径。\n启动缺失驱动可能自动使能并使夹爪运动。\n请在下面输入框输入 REPLAY，然后点击确认。'
        self.confirm_entry(text,self._prepare_confirmed)
    def confirm_entry(self,text,callback):
        generation=self.generation
        dialog=tk.Toplevel(self.root);dialog.title('人工确认');ttk.Label(dialog,text=text,padding=15).pack()
        value=tk.StringVar();entry=ttk.Entry(dialog,textvariable=value,width=35);entry.pack(pady=10);entry.focus_set()
        def confirm():
            if value.get().strip()=='REPLAY':
                dialog.destroy()
                if not self.closing and generation==self.generation:
                    self.generation+=1
                    callback()
        dialog.transient(self.root)
        confirm_button = ttk.Button(dialog, text='确认', command=confirm, state='disabled')
        confirm_button.pack(pady=4)
        ttk.Button(dialog, text='取消', command=dialog.destroy).pack(pady=(0, 10))
        value.trace_add('write', lambda *_: confirm_button.configure(
            state='normal' if value.get().strip() == 'REPLAY' else 'disabled'))
        entry.bind('<Return>', lambda _: confirm())
        # No modal nested event loop: terminal/GUI space remains serviced.
    def _prepare_confirmed(self):
        record=self.selected
        try:
            speed=float(self.speed.get());fps=float(self.fps.get()) if self.fps.get().strip() else None
            import math
            if not math.isfinite(speed) or not 0<speed<=2:raise ValueError('倍率须在(0,2]')
        except (ValueError,tk.TclError) as exc:self.status.set(str(exc));return
        generation=self.generation
        def prepare():
            data=record if record['path'] is None else self.helper('read',record['path'],*([fps] if fps is not None else []))
            with self.device_lock:
                if self.closing or generation!=self.generation:raise RuntimeError('准备已取消')
                self.backend.prepare_devices(arms=True)
            deadline=time.monotonic()+35
            while True:
                if self.closing or generation!=self.generation:raise RuntimeError('准备已取消')
                try:self.backend.check_control();self.backend.get_state();break
                except RuntimeError:
                    if time.monotonic()>deadline:raise RuntimeError('35秒内驱动/反馈未就绪')
                    time.sleep(.1)
            return data,speed
        self.worker(prepare,'prepared')
    def gripper(self):
        if self.controller.state!='await_gripper':return
        q=self.controller.positions[0]
        self.confirm_entry(f'将夹爪调整到记录开度：左 {q[6]*1000:.1f}mm，右 {q[13]*1000:.1f}mm。\n确认不会夹住或松开物体后输入 REPLAY。',lambda:self.act(self.controller.confirm_gripper))
    def act(self,fn):
        try:fn()
        except Exception as exc:self.status.set(str(exc));print(str(exc),flush=True)
    def _space(self,event):
        self.pause();return 'break'
    def pause(self):
        if self.busy and self.pending != 'prepared':return
        if self.busy:self.status.set('已取消运动准备，等待后台收尾。')
        self.generation+=1
        self.act(self.controller.pause)
    def reset(self):
        self.generation+=1
        self.act(self.controller.reset)
        self.status.set('')
        self.refresh_workflow()
    def tick(self):
        try:
            while True:
                event,value=self.events.get_nowait()
                if event=='pause':self.pause();continue
                self.busy=False
                generation,value=value
                if self.closing or generation!=self.generation:continue
                if event=='error':self.status.set(value);print(value,flush=True)
                elif event=='catalog':
                    self.records=value['episodes'];self.render_catalog()
                    for error in value['errors']:print('跳过：',error,flush=True)
                elif event=='prepared':
                    data,speed=value
                    self.act(lambda:(self.controller.arm(True),self.controller.prepare(data['positions'],data['times'],speed=speed)))
                elif event=='cameras':self.status.set('三路相机画面已就绪，可以开始对齐。')
        except queue.Empty:pass
        self.act(self.controller.tick)
        state=self.controller.state
        if state!=self.last_state:
            text=LABELS.get(state,state)+('；'+self.controller.error if self.controller.error else '')
            if state == 'fault':self.status.set(self.controller.error)
            elif state != 'alignment':self.status.set('')
            if state != 'alignment' or self.selected:print(text,flush=True)
            self.last_state=state
        self.refresh_workflow()
        if self.selected:
            try:self.render_overlay()
            except Exception as exc:self.status.set(str(exc))
        if not self.closing:self.root.after(30,self.tick)
    def open_alignment(self):
        if self.selected is None or self.controller.state != 'alignment':
            return
        if self.alignment_window is not None:
            self.alignment_window.deiconify()
            self.alignment_window.lift()
            return

        window = tk.Toplevel(self.root)
        self.alignment_window = window
        window.title('大图对齐 · 前方相机（head）')
        window.attributes('-fullscreen', True)
        window.protocol('WM_DELETE_WINDOW', self.close_alignment)
        window.bind('<Escape>', lambda _: self.close_alignment())

        ttk.Label(window, text='2 / 5  对齐现场', style='Stage.TLabel',
                  padding=(16, 10)).pack(fill='x')
        controls = ttk.Frame(window, padding=(16, 8))
        controls.pack(fill='x')
        self.alignment_camera = tk.StringVar(value='front')
        for name, label in CAMERA_LABELS.items():
            ttk.Radiobutton(controls, text=label, variable=self.alignment_camera,
                            value=name).pack(side='left', padx=(0, 8))

        ttk.Label(controls, text='实时').pack(side='left')
        ttk.Scale(controls, from_=0, to=1, variable=self.alpha, length=240).pack(side='left', padx=6)
        ttk.Label(controls, text='记录首帧').pack(side='left')
        self.alignment_status = tk.StringVar(value='等待画面…')
        ttk.Label(window, textvariable=self.alignment_status, padding=(10, 0, 10, 6)).pack(anchor='w')
        footer = ttk.Frame(window, padding=10)
        footer.pack(side='bottom', fill='x')
        ttk.Button(footer, text='退出全屏 [Esc]', command=self.close_alignment).pack(side='right')
        blocked = not self.demo and not self.config.get('hold_verified', False)
        if blocked:
            ttk.Label(footer, text='对齐后需先完成原位保持验证，才能开始真实回放。').pack(side='left')
        else:
            ttk.Button(footer, text='对齐完成 → 进入回放确认', style='Workflow.TButton',
                       command=self.finish_alignment).pack(side='left')
        self.alignment_canvas = tk.Canvas(window, background='#171a20', highlightthickness=0)
        self.alignment_canvas.pack(fill='both', expand=True)
        self.alignment_photo = None
        self.alignment_rendered_at = 0

    def finish_alignment(self):
        self.close_alignment()
        self.root.lift()
        self.root.focus_set()
        message = '下一步：按弹窗提示确认，机械臂随后移向记录起点。'
        if self.busy:
            message = '下一步：等待相机准备完成，再看主窗口的回放按钮。'
        elif not self.demo and not self.config.get('hold_verified', False):
            message = '当前允许预览和对齐。原位保持尚未验证，真实回放暂不可用。'
        self.status.set(message)
        if not self.busy and (self.demo or self.config.get('hold_verified', False)):
            self.prepare()

    def close_alignment(self):
        if self.alignment_window is not None:
            self.alignment_window.destroy()
            self.alignment_window = None
            self.alignment_photo = None

    def overlay_image(self, camera, images, bounds):
        reference = self.record_image(self.selected, camera, 0)
        resolution = f'{reference.width}×{reference.height}'
        display = ImageOps.contain(reference, bounds)
        item = images.get(camera)
        if item is not None and time.monotonic() - item[1] < 1:
            live = Image.fromarray(item[0])
            if live.size != reference.size:
                status = (f'实时 {live.width}×{live.height}，数据 {resolution}。'
                          '请以匹配分辨率启动相机后再对齐。')
                return display, status
            blended = Image.blend(live, reference, self.alpha.get())
            return ImageOps.contain(blended, bounds), f'实时叠加 · {resolution}'
        if self.demo:
            return display, f'模拟画面 · {resolution}'
        status = '实时画面已过期，仅显示记录首帧' if item is not None else '等待实时画面，仅显示记录首帧'
        return display, f'{status} · {resolution}'

    def render_overlay(self):
        images = self.backend.get_images()
        self.canvas.delete('all')
        self.live_photos = []
        column_width = max(1, self.canvas.winfo_width() // 3)
        for i, (camera, label) in enumerate(CAMERA_LABELS.items()):
            blended, status = self.overlay_image(camera, images, (max(1, column_width - 12), 175))
            photo = ImageTk.PhotoImage(blended)
            self.live_photos.append(photo)
            self.canvas.create_image(i*column_width+4, 45, image=photo, anchor='nw')
            self.canvas.create_text(i*column_width+6, 5, text=f'{label} · {status}', anchor='nw', width=max(1, column_width-12))
        if self.alignment_window is not None and time.monotonic() - self.alignment_rendered_at >= .10:
            canvas = self.alignment_canvas
            width, height = canvas.winfo_width(), canvas.winfo_height()
            if min(width, height) > 1:
                camera = self.alignment_camera.get()
                blended, status = self.overlay_image(camera, images, (width, height))
                self.alignment_photo = ImageTk.PhotoImage(blended)
                canvas.delete('all')
                canvas.create_image(width//2, height//2, image=self.alignment_photo)
                self.alignment_status.set(f'{CAMERA_LABELS[camera]} · {status}')
                self.alignment_rendered_at = time.monotonic()

    def close(self):
        if self.closing:return
        self.closing=True;self.generation+=1
        try:self.pause()
        finally:
            self.listener.close()
            with self.device_lock:self.backend.close()
            for timer in self.root.tk.call("after", "info"):
                self.root.after_cancel(timer)
            self.root.destroy()

def main(argv=None):
    parser=argparse.ArgumentParser(description='从臂轨迹选择、现场叠加对齐与回放')
    parser.add_argument('--config',required=True);parser.add_argument('--dataset-dir');parser.add_argument('--demo',action='store_true')
    args=parser.parse_args(argv)
    if not args.demo and not args.dataset_dir:parser.error('请指定 --dataset-dir')
    config=load_config(args.config);root=tk.Tk()
    app=None
    try:
        app=ReplayApp(root,config,args.dataset_dir,args.demo);root.mainloop()
    except KeyboardInterrupt:
        if app is not None:app.close()
        else:root.destroy()
if __name__=='__main__':main()
