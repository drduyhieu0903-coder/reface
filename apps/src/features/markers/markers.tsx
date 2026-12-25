import { useEffect, useState, type FormEvent } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { ScanLine, FileText, Loader2, CircleCheck, Download } from "lucide-react";
import { json, request, saveBlob } from "@/shared/api/client";
import { type OutputFile } from "@/shared/api/types";
import { bytes } from "@/shared/lib/utils";
import {
  PageHeader,
  Field,
  ErrorMessage,
  Loading,
  DownloadButton,
} from "@/shared/components/common";
import { Input } from "@/shared/ui/input";
import { Button } from "@/shared/ui/button";
import { useLocale } from "@/shared/i18n/locale";
type MarkerSettings = { dictionary: string; id: number; size: number; dpi: number };

export function MarkersPage() {
  const { t } = useLocale();
  const [dictionary, setDictionary] = useState("DICT_4X4_50");
  const [id, setId] = useState(0);
  const [size, setSize] = useState(30);
  const [dpi, setDpi] = useState(300);
  const [preview, setPreview] = useState<{
    blob: Blob;
    url: string;
    name: string;
    settings: MarkerSettings;
  }>();
  useEffect(
    () => () => {
      if (preview) URL.revokeObjectURL(preview.url);
    },
    [preview],
  );
  const sheets = useQuery({
    queryKey: ["marker-sheets"],
    queryFn: () => json<{ items: OutputFile[] }>("/api/v1/markers/sheets"),
  });
  const generate = useMutation({
    mutationFn: async (settings: MarkerSettings) => {
      const response = await request("/api/v1/markers", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dictionary: settings.dictionary,
          marker_id: settings.id,
          size_mm: settings.size,
          dpi: settings.dpi,
        }),
      });
      return { blob: await response.blob(), settings };
    },
    onSuccess: ({ blob, settings }) => {
      setPreview({
        blob,
        url: URL.createObjectURL(blob),
        name: `aruco_${settings.dictionary}_id${settings.id}_${settings.size}mm.png`,
        settings,
      });
    },
  });
  function submit(e: FormEvent) {
    e.preventDefault();
    generate.mutate({ dictionary, id, size, dpi });
  }
  return (
    <>
      <PageHeader title={t("Markers", "Marker")} />
      <div className="analysis-layout">
        <section className="surface p-6">
          <h2>{t("Generate ArUco Marker", "Tạo marker ArUco")}</h2>
          <form className="space-y-5 mt-6" onSubmit={submit}>
            <Field label={t("Dictionary", "Từ điển")} id="marker-dictionary">
              <select
                id="marker-dictionary"
                value={dictionary}
                onChange={(e) => setDictionary(e.target.value)}
              >
                {[
                  "DICT_4X4_50",
                  "DICT_4X4_100",
                  "DICT_5X5_100",
                  "DICT_6X6_250",
                  "DICT_7X7_250",
                  "DICT_ARUCO_ORIGINAL",
                ].map((d) => (
                  <option key={d}>{d}</option>
                ))}
              </select>
            </Field>
            <div className="form-grid">
              <Field label={t("Marker ID", "ID marker")} id="marker-id" hint={t("Depends on dictionary, e.g., DICT_4X4_50 uses 0–49.", "Giới hạn theo từ điển, ví dụ DICT_4X4_50 dùng 0–49.")}>
                <Input
                  id="marker-id"
                  type="number"
                  min={0}
                  step={1}
                  value={id}
                  required
                  onChange={(e) => setId(Number(e.target.value))}
                />
              </Field>
              <Field label={t("Size (mm)", "Kích thước (mm)")} id="marker-size">
                <Input
                  id="marker-size"
                  type="number"
                  min="0.1"
                  max="300"
                  step="0.1"
                  value={size}
                  required
                  onChange={(e) => setSize(Number(e.target.value))}
                />
              </Field>
            </div>
            <Field label={t("Resolution (DPI)", "Độ phân giải (DPI)")} id="marker-dpi">
              <Input
                id="marker-dpi"
                type="number"
                min={72}
                max={1200}
                value={dpi}
                required
                onChange={(e) => setDpi(Number(e.target.value))}
              />
            </Field>
            {generate.isError && <ErrorMessage error={generate.error} />}
            <Button type="submit" disabled={generate.isPending}>
              {generate.isPending ? (
                <Loader2 className="animate-spin" />
              ) : (
                <ScanLine />
              )}
              {generate.isPending ? t("Generating…", "Đang tạo marker…") : t("Generate marker", "Tạo marker")}
            </Button>
          </form>
          <p role="status" className="sr-only">
            {preview && t(
              `Generated marker ID ${preview.settings.id}, ${preview.settings.size} mm, ${preview.settings.dpi} DPI.`,
              `Đã tạo marker ID ${preview.settings.id}, ${preview.settings.size} mm, ${preview.settings.dpi} DPI.`,
            )}
          </p>
          {!preview && (
            <div className="marker-empty viewfinder is-dashed" aria-hidden="true">
              <ScanLine size={26} />
              <span>{t("Marker preview will appear here", "Ảnh marker sẽ hiện ở đây sau khi tạo")}</span>
            </div>
          )}
          {preview && (
            <section className="marker-preview" aria-labelledby="marker-preview-title">
              <h3 id="marker-preview-title" className="marker-preview-heading">
                <CircleCheck size={18} aria-hidden="true" />
                {t("Generated marker", "Marker đã tạo")}
              </h3>
              <div className="marker-preview-body">
                <figure className="marker-preview-figure">
                  <div className="marker-preview-stage">
                    <img
                      src={preview.url}
                      alt={`Marker ${preview.settings.dictionary}, ID ${preview.settings.id}`}
                      width={240}
                      height={240}
                    />
                  </div>
                  <figcaption>PNG · {bytes(preview.blob.size)}</figcaption>
                </figure>
                <dl className="marker-preview-meta">
                  <div className="marker-preview-dictionary">
                    <dt>{t("Dictionary", "Từ điển")}</dt>
                    <dd>{preview.settings.dictionary}</dd>
                  </div>
                  <div><dt>{t("Marker ID", "ID marker")}</dt><dd>{preview.settings.id}</dd></div>
                  <div><dt>{t("Size", "Kích thước")}</dt><dd>{preview.settings.size} mm</dd></div>
                  <div><dt>{t("Resolution", "Độ phân giải")}</dt><dd>{preview.settings.dpi} DPI</dd></div>
                </dl>
              </div>
              <div className="marker-preview-footer">
                <Button onClick={() => saveBlob(preview.blob, preview.name)}>
                  <Download aria-hidden="true" />
                  {t("Download PNG", "Tải PNG")}
                </Button>
              </div>
            </section>
          )}
        </section>
        <section className="surface p-6">
          <h2>{t("How to use markers", "Cách dùng marker")}</h2>
          <ol className="marker-steps">
            <li><strong>{t("Print", "In")}</strong><span>{t("Print at exact scale with no page resizing.", "In marker ở đúng kích thước đã chọn, không co giãn trang.")}</span></li>
            <li><strong>{t("Place", "Đặt")}</strong><span>{t("Mount flat beside the face without obstructing it.", "Dán bảng cạnh khuôn mặt, phẳng và không bị che.")}</span></li>
            <li><strong>{t("Record", "Quay")}</strong><span>{t("Move slowly around the face while keeping the marker in frame.", "Quay chậm quanh mặt, giữ marker trong khung hình.")}</span></li>
          </ol>
          {sheets.isLoading ? (
            <Loading />
          ) : sheets.isError ? (
            <ErrorMessage error={sheets.error} retry={() => sheets.refetch()} />
          ) : sheets.data?.items.length ? (
            <ul className="sheet-list">
              {sheets.data.items.map((sheet) => (
                <li key={sheet.name}>
                  <FileText size={24} />
                  <div>
                    <strong>{sheet.name}</strong>
                    <p className="hint">PDF · {bytes(sheet.size_bytes)}</p>
                  </div>
                  <DownloadButton
                    path={`/api/v1/markers/sheets/${encodeURIComponent(sheet.name)}`}
                    name={sheet.name}
                  >
                    {t("Download PDF", "Tải PDF")}
                  </DownloadButton>
                </li>
              ))}
            </ul>
          ) : (
            <p className="hint mt-4">{t("No pre-built A4 sheets available. Use the marker generator on the left.", "Chưa có tờ A4 in sẵn. Dùng ảnh marker đã tạo ở bên trái.")}</p>
          )}
        </section>
      </div>
    </>
  );
}
