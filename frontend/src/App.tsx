import React, { useCallback, useEffect, useState } from 'react';
import { getHealth } from './api/client';
import { CompareWorkbench } from './components/CompareWorkbench';
import { DatasetExplorer } from './components/DatasetExplorer';
import { EvalWorkspace, type SharedApiCredentials } from './components/EvalWorkspace';
import { ExperimentArchive } from './components/ExperimentArchive';
import { ResearchOverview } from './components/ResearchOverview';
import { Sidebar, type TabKey } from './components/Sidebar';
import { SimulatorDiagnosis } from './components/SimulatorDiagnosis';
import type { HealthInfo, ItemEvidencePreview, LocalModelSpec } from './types/api';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabKey>('eval-center');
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

  const handleSendEvidenceToDiagnosis = useCallback((evidence: ItemEvidencePreview) => {
    setHandoffEvidence(evidence);
    setActiveTab('simulator');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, []);

  return (
    <div className="app-shell">
      <Sidebar activeTab={activeTab} onSelectTab={setActiveTab} health={health} />
      <div className="main-stage">
        <main className="stage-inner">
          <div hidden={activeTab !== 'eval-center'}>
            <EvalWorkspace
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
