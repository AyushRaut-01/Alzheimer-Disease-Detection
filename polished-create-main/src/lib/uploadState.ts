type Pending = { file: File; meta: { fileName: string; fileSize: number; age: number; gender: string; xai: string } } | null;

let pendingUpload: Pending = null;

export const setPendingUpload = (file: File | null, meta?: { fileName: string; fileSize: number; age: number; gender: string; xai: string }) => {
  if (!file || !meta) {
    pendingUpload = null;
  } else {
    pendingUpload = { file, meta };
  }
};

export const getPendingUpload = (): Pending => {
  return pendingUpload;
};

export const clearPendingUpload = () => {
  pendingUpload = null;
};
