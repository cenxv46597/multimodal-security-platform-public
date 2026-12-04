import React, { useEffect, useRef } from 'react';
import type { ItemEvidencePreview } from '../types/api';
import { SUITE_LABELS } from '../utils/format';

const EVIDENCE_STATUS_LABELS: Record<ItemEvidencePreview['clean_status'], string> = {
  verified: '与评测记录的 SHA-256 图像指纹一致',
  reconstructed: '按当前资料重建，旧记录无图像指纹',
  unavailable: '当前环境无法还原此图像（缺少原始数据资产）',
};

interface EvidenceDialogProps {
  open: boolean;
  sampleId: string;
  loading: boolean;
  error: string | null;
  evidence: ItemEvidencePreview | null;
  onClose: () => void;
  onSendToDiagnosis: (evidence: ItemEvidencePreview) => void;
}

export const EvidenceDialog: React.FC<EvidenceDialogProps> = ({
  open,
  sampleId,
  loading,
  error,
  evidence,
  onClose,
  onSendToDiagnosis,
}) => {
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open && !dlg.open) {
      dlg.showModal?.();
    } else if (!open && dlg.open) {
      dlg.close?.();
    }
  }, [open]);

  return (
    <dialog
      id="eval-evidence-dialog"
      ref={dialogRef}
      onClose={onClose}
      aria-labelledby="eval-evidence-title"
    >
      <div className="card-head">
        <div>
          <h2 id="eval-evidence-title">图像证据 · {sampleId}</h2>
          <p id="eval-evidence-status" className="subtle" role="status">
            {loading
              ? '正在读取原始样本和测试输入并核验 SHA-256 指纹…'
              : error
                ? `读取图像证据失败：${error}`
                : evidence
                  ? `${SUITE_LABELS[evidence.suite] || evidence.suite} · ${evidence.condition}`
                  : ''}
          </p>
        </div>
        <button type="button" className="btn-ghost btn-sm" onClick={onClose}>
          关闭
        </button>
      </div>

      {evidence && (
        <>
          <div id="eval-evidence-images" className="sim-gallery evidence-gallery">
            {(
              [
                ['原始样本', evidence.clean_data_url, evidence.clean_status],
                ['测试输入', evidence.tested_data_url, evidence.tested_status],
              ] as const
            ).map(([label, url, state]) => (
              <figure key={label} className="dataset-card">
                {url && <img src={url} alt={label} />}
                <figcaption className="dataset-caption">
                  <strong>{label}</strong>
                  <span className="subtle">{EVIDENCE_STATUS_LABELS[state]}</span>
                </figcaption>
              </figure>
            ))}
          </div>
          {evidence.clean_data_url && (
            <button
              id="eval-evidence-diagnose"
              type="button"
              className="btn-primary btn-sm"
              onClick={() => onSendToDiagnosis(evidence)}
            >
              带入单图诊断 →
            </button>
          )}
        </>
      )}
    </dialog>
  );
};
