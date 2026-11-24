/**
 * API Service Client for Audiobook Studio Backend.
 * Encapsulates all network endpoints.
 * Easily switchable host or mock API mode without altering UI components.
 */

const API_BASE = '/api';

export const api = {
  // 1. System Health & Memory Monitor
  async getHealth() {
    const res = await fetch(`${API_BASE}/health`);
    return await res.json();
  },

  async getSystemMemory() {
    const res = await fetch(`${API_BASE}/system/memory`);
    return await res.json();
  },

  // 2. Ingest Service (URL Scrape & File Upload)
  async scrapeUrl(url) {
    const res = await fetch(`${API_BASE}/ingest/url`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url }),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Lỗi cào dữ liệu từ URL.');
    }
    return await res.json();
  },

  async uploadFile(file) {
    const formData = new FormData();
    formData.append('file', file);
    const res = await fetch(`${API_BASE}/ingest/file`, {
      method: 'POST',
      body: formData,
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Lỗi tải và đọc tệp.');
    }
    return await res.json();
  },

  async formatScript(text) {
    const res = await fetch(`${API_BASE}/ingest/format-script`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Lỗi định dạng kịch bản.');
    }
    return await res.json();
  },

  // 3. Projects & Script Analysis
  async getProjects() {
    const res = await fetch(`${API_BASE}/projects`);
    return await res.json();
  },

  async getProject(projectId) {
    const res = await fetch(`${API_BASE}/projects/${projectId}`);
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Lỗi tải thông tin dự án.');
    }
    return await res.json();
  },

  async createProject(data) {
    const res = await fetch(`${API_BASE}/projects`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Lỗi tạo dự án.');
    }
    return await res.json();
  },

  async analyzeProject(projectId) {
    const res = await fetch(`${API_BASE}/projects/${projectId}/analyze`, {
      method: 'POST',
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Lỗi phân tích kịch bản.');
    }
    return await res.json();
  },

  async updateSegments(projectId, segments) {
    const res = await fetch(`${API_BASE}/projects/${projectId}/update-segments`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ segments }),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Lỗi cập nhật phân đoạn.');
    }
    return await res.json();
  },

  // 4. TTS Synthesis & Streaming
  async getSynthesisProgress(projectId) {
    try {
      const res = await fetch(`${API_BASE}/projects/${projectId}/progress`);
      if (!res.ok) return null;
      return await res.json();
    } catch (e) {
      return null;
    }
  },

  async synthesizeProject(projectId, options = {}) {
    const res = await fetch(`${API_BASE}/projects/${projectId}/synthesize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(options),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'Lỗi tổng hợp âm thanh.');
    }
    return await res.json();
  },

  getAudioUrl(filename) {
    return `${API_BASE}/audio/${filename}`;
  },

  async getSpectrogram(filename) {
    try {
      const res = await fetch(`${API_BASE}/audio/${filename}/spectrogram`);
      if (!res.ok) return null;
      return await res.json();
    } catch (e) {
      return null;
    }
  },
};

