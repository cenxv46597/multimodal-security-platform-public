import { useEffect, useRef, useState } from 'react';
import { deleteUserDataset, fetchUserDatasets, importUserDataset } from '../api/client';
import type { UserDataset } from '../types/api';
import { triggerDownload } from '../utils/format';

const labels: Record<string, string> = {
  ship: '舰船', aircraft: '飞机', car: '车辆', tank: '储罐', bridge: '桥梁', harbor: '港口',
};
const MiB = 1024 * 1024;

function asDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error(`无法读取 ${file.name}`));
    reader.readAsDataURL(file.type ? file : new Blob([file], { type: 'image/png' }));
  });
}

export function UserDatasetPicker({ selected, onSelect }: {
  selected: UserDataset | null;
  onSelect: (dataset: UserDataset | null) => void;
}) {
  const [datasets, setDatasets] = useState<UserDataset[]>([]);
  const [showImport, setShowImport] = useState(false);
  const [name, setName] = useState('');
  const [images, setImages] = useState<File[]>([]);
  const [csv, setCsv] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState('');
  const [error, setError] = useState('');
  const upload = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    void fetchUserDatasets(controller.signal).then(
      (items) => setDatasets((previous) => [...previous, ...items.filter((item) => !previous.some((p) => p.id === item.id))]),
      (reason: unknown) => {
        if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : '读取数据集失败');
      },
    );
    return () => {
      controller.abort();
      upload.current?.abort();
    };
  }, []);

  const handleImport = async () => {
    setError('');
    setResult('');
    if (!name.trim() || !images.length) {
      setError('请填写数据集名称并选择图片。');
      return;
    }
    const csvSize = csv?.size ?? 0;
    if (images.length > 120 || images.some((image) => image.size > 4 * MiB) || csvSize > 64 * 1024) {
      setError('一次最多 120 张图，单图不超过 4 MiB，标签 CSV 不超过 64 KiB。');
      return;
    }
    const size = images.reduce((sum, file) => sum + Math.ceil(file.size / 3) * 4, csvSize);
    if (size >= 32 * MiB) {
      setError('导入请求超过 32 MiB，请压缩图片或减少本批图片。');
      return;
    }
    const controller = new AbortController();
    upload.current = controller;
    setBusy(true);
    try {
      const payload = [];
      for (const image of images) {
        if (controller.signal.aborted) return;
        payload.push({ filename: image.name, data_url: await asDataUrl(image) });
      }
      const body = JSON.stringify({ name: name.trim(), labels_csv: csv ? await csv.text() : null, images: payload });
      if (new Blob([body]).size > 32 * MiB) throw new Error('导入请求超过 32 MiB。');
      const dataset = await importUserDataset(body, controller.signal);
      if (controller.signal.aborted) return;
      setDatasets((previous) => [dataset, ...previous.filter((item) => item.id !== dataset.id)]);
      onSelect(dataset);
      setResult(`已导入并选择 ${dataset.name}，共 ${dataset.sample_count} 张。`);
      setShowImport(false);
      setName('');
      setImages([]);
      setCsv(null);
    } catch (reason) {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : '导入失败');
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  };

  const handleDelete = async () => {
    if (!selected || busy) return;
    setError('');
    setResult('');
    setBusy(true);
    try {
      await deleteUserDataset(selected.id);
      setDatasets((previous) => previous.filter((item) => item.id !== selected.id));
      setResult(`已移除自有数据集 ${selected.name}。`);
      onSelect(null);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : '删除失败');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="surface-card user-dataset-picker">
      <div className="field">
        <label htmlFor="eval-user-dataset">已导入的数据集</label>
        <select id="eval-user-dataset" value={selected?.id ?? ''}
          onChange={(e) => onSelect(datasets.find((dataset) => dataset.id === e.target.value) ?? null)}>
          <option value="">选择数据集</option>
          {datasets.map((dataset) => (
            <option key={dataset.id} value={dataset.id}>
              {dataset.name} · {dataset.sample_count} 张 · {dataset.has_reference_labels ? '有标签' : '无标签'} · {dataset.id.slice(0, 8)}
            </option>
          ))}
        </select>
      </div>
      {selected && (
        <p className="subtle">
          {selected.has_reference_labels
            ? Object.entries(selected.class_counts).map(([key, count]) => `${labels[key] ?? key} ${count} 张`).join(' · ')
            : '无参考标签，可查看每张图的预测、退化变化与安全边界响应。'}
        </p>
      )}
      <div className="actions-inline">
        <button type="button" className="btn-ghost btn-sm" aria-expanded={showImport}
          disabled={busy} onClick={() => setShowImport(!showImport)}>
          {showImport ? '收起导入' : '导入图片和标签'}
        </button>
        {selected && (
          <button id="user-dataset-delete" type="button" className="btn-danger-ghost btn-sm"
            disabled={busy} onClick={() => void handleDelete()}>
            删除所选数据集
          </button>
        )}
      </div>
      {showImport && (
        <div className="user-dataset-import">
          <p className="subtle">选择 1–120 张 PNG、JPEG、BMP 或 WebP，单图最多 4 MiB。CSV 中每一行的文件名须与所选图片对应。</p>
          <div className="form-grid">
            <div className="field">
              <label htmlFor="user-dataset-name">数据集名称</label>
              <input id="user-dataset-name" value={name} maxLength={80} disabled={busy}
                onChange={(e) => setName(e.target.value)}
                onKeyDown={(e) => { if (e.key === 'Enter') e.preventDefault(); }} />
            </div>
            <div className="field">
              <label htmlFor="user-dataset-images">图片文件</label>
              <input type="file" id="user-dataset-images" multiple accept=".png,.jpg,.jpeg,.bmp,.webp" disabled={busy}
                onChange={(e) => setImages(Array.from(e.target.files ?? []))} />
            </div>
            <div className="field">
              <label htmlFor="user-dataset-labels">参考标签 CSV（可选）</label>
              <input type="file" id="user-dataset-labels" accept=".csv,text/csv" disabled={busy}
                onChange={(e) => setCsv(e.target.files?.[0] ?? null)} />
            </div>
          </div>
          <p className="subtle">只有为每张图提供参考标签才能计算准确率和错分率。可用标签 {Object.keys(labels).join('、')}。导入时将图像转成灰度，长边最多 1024 像素。</p>
          <div className="actions-inline">
            <button type="button" className="btn-primary btn-sm" disabled={busy} onClick={() => void handleImport()}>
              {busy ? '正在导入…' : '导入数据集'}
            </button>
            <button type="button" className="btn-ghost btn-sm" onClick={() =>
              triggerDownload('sar-labels.csv', 'filename,label\nexample.png,ship\n', 'text/csv;charset=utf-8')}>
              下载标签模板
            </button>
          </div>
        </div>
      )}
      {error && <p role="alert">{error}</p>}
      {result && <p role="status">{result}</p>}
    </div>
  );
}
