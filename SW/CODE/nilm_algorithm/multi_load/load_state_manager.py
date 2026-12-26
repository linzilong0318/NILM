"""活跃负载列表管理 + 电量统计。

核心功能：
  1. 维护活跃负载列表（on 加入 / off 移除 / ΔP 匹配 / 不确定标记）
  2. 实时功率跟踪（活跃列表记录每负载的稳态功率）
  3. 电量统计（分钟级 / 小时级，功率×时间积分）

数据结构：
  ActiveLoad:
    - channel: 通道号
    - device: 识别出的设备名
    - power: 当前稳态功率 (W)
    - on_time: 开启时刻 (epoch)
    - confidence: 识别置信度
    - uncertain: 是否标记为不确定
    - event_id: 对应的检测事件 ID

  PowerRecord:
    - timestamp: 时刻
    - channel: 通道
    - total_power: 通道总功率
    - loads: 该时刻活跃负载列表

  EnergyReport:
    - 按分钟/小时聚合每负载的用电量 (Wh)
"""
from __future__ import annotations

import os
import sys
import datetime
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
from collections import defaultdict

import numpy as np
import pandas as pd


@dataclass
class ActiveLoad:
    """活跃负载。"""
    channel: int
    device: str
    power: float                # 稳态功率 (W)
    on_time: float              # 开启时刻 (epoch)
    confidence: float = 1.0     # 识别置信度
    uncertain: bool = False     # 是否标记为不确定
    event_id: int = 0           # 对应事件 ID
    delta_p: float = 0.0        # 投切时的功率变化量


@dataclass
class PowerRecord:
    """功率记录（用于积分计算电量）。"""
    timestamp: float
    channel: int
    total_power: float          # 通道总功率
    load_powers: Dict[str, float]  # {device: power}


class LoadStateManager:
    """活跃负载列表管理器。

    处理事件流，维护每通道的活跃负载列表，
    并记录功率变化用于后续电量统计。

    on 事件：
      1. 识别负载类型
      2. 加入活跃列表
      3. 记录功率

    off 事件：
      1. 按 |ΔP| 匹配最接近的活跃负载
      2. 从活跃列表移除
      3. 如果多个匹配或无匹配，标记为不确定

    识别错误修正：
      如果后续 off 事件的 ΔP 与活跃负载不符，标记为 uncertain
    """

    def __init__(self, power_threshold: float = 20.0):
        """
        Parameters
        ----------
        power_threshold : float
            最小功率变化量 (W)，低于此值的事件忽略
        """
        self.power_threshold = power_threshold
        # 每通道的活跃负载列表
        self.active_loads: Dict[int, List[ActiveLoad]] = defaultdict(list)
        # 功率记录（用于电量积分）
        self.power_records: List[PowerRecord] = []
        # 事件历史
        self.event_history: List[dict] = []
        self._event_id = 0

    def process_event(
        self,
        channel: int,
        event_type: str,
        timestamp: float,
        delta_p: float,
        device: str = '',
        confidence: float = 1.0,
        pre_p: float = 0.0,
        post_p: float = 0.0,
    ) -> Optional[ActiveLoad]:
        """处理一个事件，更新活跃负载列表。

        Parameters
        ----------
        channel : 通道号
        event_type : 'on' or 'off'
        timestamp : 事件时刻 (epoch)
        delta_p : 功率变化量 (W)
        device : 识别出的设备名（由识别模型提供）
        confidence : 识别置信度
        pre_p : 事件前功率
        post_p : 事件后功率

        Returns
        -------
        被加入或移除的 ActiveLoad，或 None
        """
        if abs(delta_p) < self.power_threshold:
            return None

        self._event_id += 1
        event_id = self._event_id

        if event_type == 'on':
            return self._handle_on(
                channel, timestamp, delta_p, device, confidence,
                pre_p, post_p, event_id)
        else:
            return self._handle_off(
                channel, timestamp, delta_p, device, confidence,
                pre_p, post_p, event_id)

    def _handle_on(
        self, channel, timestamp, delta_p, device, confidence,
        pre_p, post_p, event_id
    ) -> ActiveLoad:
        """处理 on 事件：加入活跃列表。"""
        load = ActiveLoad(
            channel=channel,
            device=device if device else '未知',
            power=abs(delta_p),
            on_time=timestamp,
            confidence=confidence,
            uncertain=(confidence < 0.5),
            event_id=event_id,
            delta_p=delta_p,
        )
        self.active_loads[channel].append(load)

        # 记录功率
        self._record_power(timestamp, channel, post_p)

        # 事件历史
        self.event_history.append({
            'event_id': event_id,
            'channel': channel,
            'type': 'on',
            'timestamp': timestamp,
            'delta_p': delta_p,
            'device': device,
            'confidence': confidence,
            'pre_p': pre_p,
            'post_p': post_p,
        })

        return load

    def _handle_off(
        self, channel, timestamp, delta_p, device, confidence,
        pre_p, post_p, event_id
    ) -> Optional[ActiveLoad]:
        """处理 off 事件：按 |ΔP| 匹配并移除。"""
        active = self.active_loads[channel]
        if not active:
            return None

        abs_dp = abs(delta_p)

        # 按 |ΔP| 匹配最接近的活跃负载
        best_idx = -1
        best_diff = float('inf')
        for i, load in enumerate(active):
            diff = abs(abs(load.power) - abs_dp)
            if diff < best_diff:
                best_diff = diff
                best_idx = i

        if best_idx < 0:
            return None

        removed = active.pop(best_idx)

        # 如果匹配差异过大，标记为不确定
        if best_diff > abs_dp * 0.5:
            removed.uncertain = True

        # 记录功率
        self._record_power(timestamp, channel, post_p)

        # 事件历史
        self.event_history.append({
            'event_id': event_id,
            'channel': channel,
            'type': 'off',
            'timestamp': timestamp,
            'delta_p': delta_p,
            'device': removed.device,
            'matched_device': removed.device,
            'confidence': removed.confidence,
            'uncertain': removed.uncertain,
            'pre_p': pre_p,
            'post_p': post_p,
            'on_time': removed.on_time,
            'duration_s': timestamp - removed.on_time,
        })

        return removed

    def _record_power(self, timestamp, channel, total_power):
        """记录功率快照。"""
        load_powers = {}
        for load in self.active_loads[channel]:
            load_powers[load.device] = load.power
        self.power_records.append(PowerRecord(
            timestamp=timestamp,
            channel=channel,
            total_power=total_power,
            load_powers=load_powers.copy(),
        ))

    def get_active_loads(self, channel: Optional[int] = None) -> List[ActiveLoad]:
        """获取活跃负载列表。"""
        if channel is not None:
            return list(self.active_loads.get(channel, []))
        result = []
        for ch_loads in self.active_loads.values():
            result.extend(ch_loads)
        return result

    def get_event_history_df(self) -> pd.DataFrame:
        """获取事件历史 DataFrame。"""
        if not self.event_history:
            return pd.DataFrame()
        df = pd.DataFrame(self.event_history)
        df['time_str'] = df['timestamp'].apply(
            lambda t: datetime.datetime.fromtimestamp(t).strftime('%H:%M:%S'))
        return df

    def compute_energy(self, granularity: str = 'minute') -> pd.DataFrame:
        """计算电量统计。

        Parameters
        ----------
        granularity : 'minute' 或 'hour'

        Returns
        -------
        DataFrame: [time_bin, channel, device, energy_wh, duration_s]
        """
        if not self.event_history:
            return pd.DataFrame()

        # 从事件历史中提取每个负载的活跃区间
        intervals = []
        for ev in self.event_history:
            if ev['type'] == 'on':
                # 找对应的 off 事件
                off_ev = None
                for ev2 in self.event_history:
                    if (ev2['type'] == 'off' and
                        ev2['channel'] == ev['channel'] and
                        ev2.get('event_id', 0) > ev['event_id'] and
                        ev2.get('on_time', 0) == ev['timestamp']):
                        off_ev = ev2
                        break

                off_time = off_ev['timestamp'] if off_ev else ev['timestamp'] + 600
                duration = off_time - ev['timestamp']
                power = abs(ev['delta_p'])
                energy_wh = power * duration / 3600.0  # Wh

                intervals.append({
                    'channel': ev['channel'],
                    'device': ev['device'],
                    'on_time': ev['timestamp'],
                    'off_time': off_time,
                    'duration_s': duration,
                    'power_w': power,
                    'energy_wh': energy_wh,
                    'uncertain': ev.get('confidence', 1.0) < 0.5,
                })

        if not intervals:
            return pd.DataFrame()

        df = pd.DataFrame(intervals)

        # 按时间粒度聚合
        if granularity == 'minute':
            df['time_bin'] = df['on_time'].apply(
                lambda t: datetime.datetime.fromtimestamp(t).strftime('%Y-%m-%d %H:%M'))
        else:
            df['time_bin'] = df['on_time'].apply(
                lambda t: datetime.datetime.fromtimestamp(t).strftime('%Y-%m-%d %H:00'))

        # 聚合：按 time_bin + device 汇总电量
        agg = df.groupby(['time_bin', 'device']).agg(
            energy_wh=('energy_wh', 'sum'),
            duration_s=('duration_s', 'sum'),
            count=('energy_wh', 'count'),
        ).reset_index()

        return agg

    def compute_energy_by_device(self) -> pd.DataFrame:
        """按设备汇总总电量。"""
        if not self.event_history:
            return pd.DataFrame()

        intervals = []
        for ev in self.event_history:
            if ev['type'] == 'on':
                off_ev = None
                for ev2 in self.event_history:
                    if (ev2['type'] == 'off' and
                        ev2['channel'] == ev['channel'] and
                        ev2.get('event_id', 0) > ev['event_id'] and
                        ev2.get('on_time', 0) == ev['timestamp']):
                        off_ev = ev2
                        break

                off_time = off_ev['timestamp'] if off_ev else ev['timestamp'] + 600
                duration = off_time - ev['timestamp']
                power = abs(ev['delta_p'])
                energy_wh = power * duration / 3600.0

                intervals.append({
                    'channel': ev['channel'],
                    'device': ev['device'],
                    'on_time': datetime.datetime.fromtimestamp(ev['timestamp']).strftime('%H:%M:%S'),
                    'off_time': datetime.datetime.fromtimestamp(off_time).strftime('%H:%M:%S'),
                    'duration_s': duration,
                    'power_w': power,
                    'energy_wh': energy_wh,
                    'confidence': ev.get('confidence', 1.0),
                })

        df = pd.DataFrame(intervals)
        if df.empty:
            return df

        # 按设备汇总
        summary = df.groupby('device').agg(
            total_energy_wh=('energy_wh', 'sum'),
            total_duration_s=('duration_s', 'sum'),
            event_count=('energy_wh', 'count'),
            avg_power_w=('power_w', 'mean'),
        ).reset_index()
        summary = summary.sort_values('total_energy_wh', ascending=False)

        return summary
