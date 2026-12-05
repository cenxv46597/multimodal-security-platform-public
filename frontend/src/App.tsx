import React, { useCallback, useEffect, useState } from 'react';
import { getHealth } from './api/client';
import { CompareWorkbench } from './components/CompareWorkbench';
import { DatasetExplorer } from './components/DatasetExplorer';
import { EvalWorkspace, type SharedApiCredentials } from './components/EvalWorkspace';
import { evaluationPath } from './components/EvaluationHistory';
import { ExperimentArchive } from './components/ExperimentArchive';
import { ResearchOverview } from './components/ResearchOverview';
import { Sidebar, type TabKey } from './components/Sidebar';
import { SimulatorDiagnosis } from './components/SimulatorDiagnosis';
import type { HealthInfo, ItemEvidencePreview, LocalModelSpec } from './types/api';

function evaluationFromLocation(): string | null {
  return window.location.pathname.match(/^\/evaluations\/([0-9a-f]{32})\/?$/)?.[1] ?? null;
}

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabKey>('eval-center');
  const [evaluationId, setEvaluationId] = useState(evaluationFromLocation);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [localModels, setLocalModels] = useState<LocalModelSpec[]>([]);
  const [sharedCreds, setSharedCreds] = useState<SharedApiCredentials>({
    url: '',
    model: '',
    apiKey: '',
  });
  const [handoffEvidence, setHandoffEvidence] = useState<ItemEvidencePreview | null>(null);

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  useEffect(() => {
    const restore = () => {
      setEvaluationId(evaluationFromLocation());
      setActiveTab('eval-center');
    };
    window.addEventListener('popstate', restore);
    return () => window.removeEventListener('popstate', restore);
  }, []);

  const navigateEvaluation = useCallback((id: string | null) => {
    if (!id && window.history.state?.fromEvaluationHistory && evaluationFromLocation()) {
      window.history.back();
      return;
    }
    const path = id ? evaluationPath(id) : '/';
    if (window.location.pathname !== path) {
      window.history.pushState(id ? { fromEvaluationHistory: true } : null, '', path);
    }
    setEvaluationId(id);
    setActiveTab('eval-center');
    window.scrollTo(0, 0);
  }, []);

  const selectTab = useCallback((tab: TabKey) => {
    if (evaluationFromLocation()) {
      if (tab === 'eval-center') {
        navigateEvaluation(null);
        return;
      }
      window.history.pushState(null, '', '/');
      setEvaluationId(null);
    }
    setActiveTab(tab);
  }, [navigateEvaluation]);

  const handleSendEvidenceToDiagnosis = useCallback((evidence: ItemEvidencePreview) => {
    setHandoffEvidence(evidence);
    selectTab('simulator');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, [selectTab]);

  return (
    <div className="app-shell">
      <Sidebar activeTab={activeTab} onSelectTab={selectTab} health={health} />
      <div className="main-stage">
        <main className="stage-inner">
          <div hidden={activeTab !== 'eval-center'}>
            <EvalWorkspace
              active={activeTab === 'eval-center'}
              activeRunId={evaluationId}
              onNavigate={navigateEvaluation}
              sharedCreds={sharedCreds}
              onChangeSharedCreds={setSharedCreds}
              onLocalModelsLoaded={setLocalModels}
              onSendEvidenceToDiagnosis={handleSendEvidenceToDiagnosis}
            />
          </div>

          <div hidden={activeTab !== 'compare'}>
            <CompareWorkbench active={activeTab === 'compare'} />
          </div>

          <div hidden={activeTab !== 'overview'}>
            <ResearchOverview active={activeTab === 'overview'} />
          </div>

          <div hidden={activeTab !== 'datasets'}>
            <DatasetExplorer active={activeTab === 'datasets'} />
          </div>

          <div hidden={activeTab !== 'simulator'}>
            <SimulatorDiagnosis
              localModels={localModels}
              sharedCreds={sharedCreds}
              handoffEvidence={handoffEvidence}
              onClearHandoff={() => setHandoffEvidence(null)}
            />
          </div>

          <div hidden={activeTab !== 'workspace'}>
            <ExperimentArchive />
          </div>
        </main>
      </div>
    </div>
  );
};
