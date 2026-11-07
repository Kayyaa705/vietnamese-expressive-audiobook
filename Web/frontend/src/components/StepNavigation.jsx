import React from 'react';

export default function StepNavigation({ currentStep, setStep, project, projectList = [], onSelectProject }) {
  const steps = [
    { num: 1, label: 'Kịch Bản Đa Nguồn' },
    { num: 2, label: 'Timeline & Cảm Xúc' },
    { num: 3, label: 'Phòng Thu & Trực Quan Hóa' },
  ];

  return (
    <nav className="flex items-center justify-between border-b border-gray-200 pb-4">
      <div className="flex space-x-8">
        {steps.map((s) => {
          const isActive = currentStep === s.num;
          return (
            <button
              key={s.num}
              onClick={() => setStep(s.num)}
              className={`flex items-center space-x-2 text-sm font-semibold pb-2 border-b-2 transition ${
                isActive
                  ? 'border-black text-black'
                  : 'border-transparent text-gray-400 hover:text-gray-700'
              }`}
            >
              <span
                className={`w-6 h-6 rounded-full flex items-center justify-center text-xs ${
                  isActive ? 'bg-black text-white' : 'bg-gray-200 text-gray-700'
                }`}
              >
                {s.num}
              </span>
              <span>{s.label}</span>
            </button>
          );
        })}
      </div>

      <div className="text-xs text-gray-500 font-medium flex items-center space-x-2">
        <span>Dự án:</span>
        {projectList && projectList.length > 0 ? (
          <select
            value={project ? project.id : ''}
            onChange={(e) => onSelectProject && onSelectProject(Number(e.target.value))}
            className="border border-gray-300 rounded px-2 py-1 font-semibold text-gray-900 bg-white hover:border-gray-400 focus:outline-none focus:ring-1 focus:ring-black"
          >
            {projectList.map((p) => (
              <option key={p.id} value={p.id}>
                #{p.id} - {p.title} {p.status === 'synthesized' ? '✓ (Đã có audio)' : `(${p.status})`}
              </option>
            ))}
          </select>
        ) : (
          <span className="font-bold text-gray-900">
            {project ? `#${project.id} - ${project.title}` : 'Chưa lưu'}
          </span>
        )}
      </div>
    </nav>
  );
}

