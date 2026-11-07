import React, { useState, useEffect } from 'react';
import Header from './components/Header';
import StepNavigation from './components/StepNavigation';
import Step1_Ingest from './components/Step1_Ingest';
import Step2_Timeline from './components/Step2_Timeline';
import Step3_Studio from './components/Step3_Studio';
import { api } from './services/api';

export default function App() {
  const [currentStep, setCurrentStep] = useState(1);
  const [project, setProject] = useState(null);
  const [segments, setSegments] = useState([]);
  const [masterResult, setMasterResult] = useState(null);
  const [projectList, setProjectList] = useState([]);

  useEffect(() => {
    loadProjects();
  }, []);

  const loadProjects = async () => {
    try {
      const res = await api.getProjects();
      if (res.projects) {
        setProjectList(res.projects);
        // Nếu chưa chọn project nào và có project đã synthesized, tự động load project mới nhất
        if (!project && res.projects.length > 0) {
          const latest = res.projects[0];
          handleSelectProject(latest.id);
        }
      }
    } catch (e) {
      console.warn("Chưa thể tải danh sách dự án:", e);
    }
  };

  const handleSelectProject = async (projId) => {
    try {
      const res = await api.getProject(projId);
      setProject(res.project);
      setSegments(res.segments || []);
      setMasterResult(res.master || null);
      if (res.master) {
        setCurrentStep(3);
      } else if (res.segments && res.segments.length > 0) {
        setCurrentStep(2);
      } else {
        setCurrentStep(1);
      }
    } catch (e) {
      console.error(e);
    }
  };

  const handleStep1Complete = (proj, segs) => {
    setProject(proj);
    setSegments(segs);
    setCurrentStep(2);
    loadProjects();
  };

  const handleStep2Complete = (master) => {
    setMasterResult(master);
    setCurrentStep(3);
    loadProjects();
  };

  return (
    <div className="min-h-screen flex flex-col bg-white text-gray-900">
      <Header />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-10">
        <StepNavigation
          currentStep={currentStep}
          setStep={setCurrentStep}
          project={project}
          projectList={projectList}
          onSelectProject={handleSelectProject}
        />

        {currentStep === 1 && (
          <Step1_Ingest onComplete={handleStep1Complete} />
        )}

        {currentStep === 2 && (
          <Step2_Timeline
            project={project}
            segments={segments}
            onBack={() => setCurrentStep(1)}
            onComplete={handleStep2Complete}
          />
        )}

        {currentStep === 3 && (
          <Step3_Studio
            master={masterResult}
            onBack={() => setCurrentStep(2)}
          />
        )}
      </main>

      <footer className="border-t border-gray-200 py-6 text-center text-xs text-gray-400 bg-white">
        Khóa Luận Tốt Nghiệp: Tổng Hợp Tiếng Nói Biểu Cảm Tiếng Việt Đa Nhân Vật Cho Tác Phẩm Truyện Nói &copy; 2026.
      </footer>
    </div>
  );
}

