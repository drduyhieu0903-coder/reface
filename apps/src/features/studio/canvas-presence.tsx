import { roleText } from "@/shared/i18n/vi";
import { useLocale } from "@/shared/i18n/locale";
import type { Peer } from "@/features/collab";

type PresencePeer = Peer & { email?: string };

function initial(peer: PresencePeer): string {
  const word = peer.name.trim().split(/\s+/).at(-1) || peer.email?.trim() || "";
  return word.charAt(0).toLocaleUpperCase("vi");
}

export function CanvasPresence({ peers, you }: { peers: PresencePeer[]; you: string | null }) {
  const { t } = useLocale();
  return <div className="flex items-center gap-1" aria-label={t("Active viewers", "Người đang mở canvas")}>
    {peers.slice(0, 5).map(peer => <span key={peer.conn} title={`${peer.name} · ${roleText[peer.role]}`}
      aria-current={peer.conn === you ? "true" : undefined}
      className="inline-flex h-7 w-7 items-center justify-center rounded-full text-xs font-semibold text-white"
      style={{ backgroundColor: peer.color }}>{initial(peer)}</span>)}
    {peers.length > 5 && <span className="text-xs">+{peers.length - 5}</span>}
  </div>;
}
