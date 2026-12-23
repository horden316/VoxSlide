// Server-side (SSR) fetches need an absolute URL: in Docker this is the
// backend service on the compose network; local dev falls back to localhost.
// Guarded with typeof because this module is also bundled for the browser,
// where a bare `process` reference may not exist at runtime.
function getInternalApiBaseUrl() {
  const url =
    (typeof process !== "undefined" && process.env && process.env.INTERNAL_API_URL) ||
    "http://localhost:8000";
  return url.replace(/\/$/, "");
}

// Client-side uses relative (same-origin) URLs: the browser only ever talks to
// the page's own origin, and next.config rewrites forward /api/* to the backend.
// Previously the API base was baked in at build time as an absolute plain-HTTP
// URL; once the page was served over https through an nginx TLS proxy, every
// API call became mixed content and got blocked by the browser.
export const API_BASE_URL =
  typeof window === "undefined" ? getInternalApiBaseUrl() : "";

export type Project = {
  id: number;
  title: string;
  original_pdf_path: string | null;
  output_video_path: string | null;
  status: string;
  created_at: string;
  updated_at: string;
};

export type SlidePage = {
  id: number;
  project_id: number;
  page_number: number;
  image_url: string;
  transcript: string;
  audio_url: string | null;
  audio_duration: number | null;
  created_at: string;
  updated_at: string;
};

export type UploadPdfPage = {
  page_number: number;
  image_url: string;
  // True when the old page at this number had a transcript that was carried
  // over onto the newly rendered page.
  transcript_preserved: boolean;
};

export type Job = {
  id: number;
  project_id: number;
  type: string;
  status: string;
  progress: number;
  error_message: string | null;
  created_at: string;
  updated_at: string;
};

export type GlossaryEntry = {
  display: string;
  read: string;
};

export type TtsParamValue = number | boolean;

export type TtsConfig = {
  provider: string;
  model: string;
  default_voice: string;
  voices: {id: string; label: string}[];
  params?: Record<string, TtsParamValue> | null;
  speaker_instructs?: Record<string, string> | null;
};

export type TtsOptions = {
  provider?: string;
  voice?: string;
  language?: string;
  instruct?: string;
  tts_params?: Record<string, TtsParamValue>;
};

// Server defaults for the silence padded around each page flip.
export type VideoConfig = {
  page_lead_in_ms: number;
  page_tail_ms: number;
};

// Rendering also paces the slides; undefined fields fall back to VideoConfig.
export type RenderOptions = TtsOptions & {
  page_lead_in_ms?: number;
  page_tail_ms?: number;
};

async function parseResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    throw new Error(payload?.detail || `Request failed with ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export const api = {
  async createProject(title: string) {
    return parseResponse<Project>(
      await fetch(`${API_BASE_URL}/api/projects`, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({title}),
      }),
    );
  },
  async listProjects() {
    return parseResponse<Project[]>(await fetch(`${API_BASE_URL}/api/projects`));
  },
  async getPages(projectId: number) {
    return parseResponse<SlidePage[]>(await fetch(`${API_BASE_URL}/api/projects/${projectId}/pages`));
  },
  async getTtsConfig(provider?: string) {
    const query = provider ? `?provider=${encodeURIComponent(provider)}` : "";
    return parseResponse<TtsConfig>(await fetch(`${API_BASE_URL}/api/tts/config${query}`));
  },
  async getVideoConfig() {
    return parseResponse<VideoConfig>(await fetch(`${API_BASE_URL}/api/video/config`));
  },
  async uploadPdf(projectId: number, file: File) {
    const form = new FormData();
    form.append("file", file);
    return parseResponse<UploadPdfPage[]>(await fetch(`${API_BASE_URL}/api/projects/${projectId}/upload-pdf`, {method: "POST", body: form}));
  },
  async saveTranscript(pageId: number, transcript: string) {
    return parseResponse<SlidePage>(
      await fetch(`${API_BASE_URL}/api/pages/${pageId}`, {
        method: "PATCH",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({transcript}),
      }),
    );
  },
  async generateAudio(pageId: number, options?: TtsOptions) {
    return parseResponse<SlidePage>(
      await fetch(`${API_BASE_URL}/api/pages/${pageId}/generate-audio`, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(options || {}),
      }),
    );
  },
  async generateAudioJob(pageId: number, options?: TtsOptions) {
    return parseResponse<{job_id: number}>(
      await fetch(`${API_BASE_URL}/api/pages/${pageId}/generate-audio-job`, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(options || {}),
      }),
    );
  },
  async renderVideo(projectId: number, options?: RenderOptions, forceRegenerate = false) {
    return parseResponse<{job_id: number}>(
      await fetch(`${API_BASE_URL}/api/projects/${projectId}/render-video`, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({...(options || {}), force_regenerate: forceRegenerate}),
      }),
    );
  },
  async getJob(jobId: number) {
    return parseResponse<Job>(await fetch(`${API_BASE_URL}/api/jobs/${jobId}`));
  },
  async getGlossary(projectId: number) {
    return parseResponse<{entries: GlossaryEntry[]}>(await fetch(`${API_BASE_URL}/api/projects/${projectId}/glossary`));
  },
  async saveGlossary(projectId: number, entries: GlossaryEntry[]) {
    return parseResponse<{entries: GlossaryEntry[]}>(
      await fetch(`${API_BASE_URL}/api/projects/${projectId}/glossary`, {
        method: "PUT",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({entries}),
      }),
    );
  },
};
