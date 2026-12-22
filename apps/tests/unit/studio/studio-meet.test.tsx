import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { StudioMeet } from "@/features/studio/studio-meet";
import type { Peer } from "@/features/collab";

class FakePeerConnection {
  connectionState = "new";
  iceConnectionState = "new";
  signalingState = "stable";
  remoteDescription: RTCSessionDescription | null = null;
  onicecandidate: ((e: RTCPeerConnectionIceEvent) => void) | null = null;
  ontrack: ((e: RTCTrackEvent) => void) | null = null;
  onconnectionstatechange: (() => void) | null = null;
  oniceconnectionstatechange: (() => void) | null = null;
  addTransceiver() {
    return { direction: "recvonly", receiver: { track: { kind: "audio" } }, sender: { track: null, replaceTrack: async () => {} } };
  }
  getTransceivers() { return []; }
  addTrack() {}
  async createOffer() { return { type: "offer", sdp: "v=0" }; }
  async createAnswer() { return { type: "answer", sdp: "v=0" }; }
  async setLocalDescription() {}
  async setRemoteDescription(desc: RTCSessionDescription) { this.remoteDescription = desc; }
  async addIceCandidate() {}
  restartIce() {}
  close() { this.connectionState = "closed"; }
}

beforeEach(() => {
  vi.stubGlobal("RTCPeerConnection", FakePeerConnection);
  vi.stubGlobal("RTCSessionDescription", class { constructor(init: RTCSessionDescriptionInit) { Object.assign(this, init); } });
  vi.stubGlobal("RTCIceCandidate", class { constructor(init: RTCIceCandidateInit) { Object.assign(this, init); } });
});

const peers: Peer[] = [
  { conn: "c1", name: "BS Chủ trì", color: "#2563eb", role: "owner" },
  { conn: "c2", name: "BS Khách", color: "#10b981", role: "viewer" },
];

describe("StudioMeet viewer & calling optimizations", () => {
  it("switches cleanly between Chat and Người tham dự drawer tabs and prioritizes raised hands", async () => {
    const onMuteAll = vi.fn();
    render(
      <StudioMeet
        jobId="job-123"
        live
        you="c1"
        peers={peers}
        messages={[]}
        rtcPeers={{ c2: { audio: true, video: false } }}
        incomingSignal={null}
        onSendChat={vi.fn()}
        onRtcState={vi.fn()}
        onRtcSignal={vi.fn()}
        canModerate
        canLivestream
        raisedHands={["c2"]}
        onToggleHand={vi.fn()}
        onMuteAll={onMuteAll}
      />,
    );

    // Open Người tham dự tab
    await userEvent.click(screen.getByRole("button", { name: "Người tham dự" }));
    const listItems = screen.getAllByRole("listitem");
    expect(listItems[0]).toHaveTextContent("BS Khách"); // raised hand sorted first!
    expect(listItems[1]).toHaveTextContent("BS Chủ trì");

    await userEvent.click(screen.getByRole("button", { name: /Tắt mic cả phòng/i }));
    expect(onMuteAll).toHaveBeenCalledOnce();

    // Switch to Chat tab
    await userEvent.click(screen.getByRole("tab", { name: /Chat/i }));
    expect(screen.getByPlaceholderText(/Nhập tin nhắn/i)).toBeVisible();
  });

  it("collapses video strip into a speaking pill and toggles speaker mute", async () => {
    render(
      <StudioMeet
        jobId="job-123"
        live
        you="c1"
        peers={peers}
        messages={[]}
        rtcPeers={{ c2: { audio: true, video: false } }}
        incomingSignal={null}
        onSendChat={vi.fn()}
        onRtcState={vi.fn()}
        onRtcSignal={vi.fn()}
      />,
    );

    // Video strip collapses to compact pill
    expect(screen.getByText(/1 đang gọi/i)).toBeVisible();
    await userEvent.click(screen.getByRole("button", { name: "Thu gọn video" }));
    expect(screen.getByRole("button", { name: "Hiện video" })).toBeVisible();

    // Speaker mute toggle works cleanly
    const muteBtn = screen.getByRole("button", { name: "Tắt loa" });
    await userEvent.click(muteBtn);
    expect(screen.getByRole("button", { name: "Bật loa" })).toBeVisible();
  });

  it("flips video strip dock side away from right nav panel", async () => {
    render(
      <StudioMeet
        jobId="job-123"
        live
        you="c1"
        peers={peers}
        messages={[]}
        rtcPeers={{ c2: { audio: true, video: false } }}
        incomingSignal={null}
        onSendChat={vi.fn()}
        onRtcState={vi.fn()}
        onRtcSignal={vi.fn()}
      />,
    );
    const swapBtn = screen.getByRole("button", { name: "Đổi vị trí khung video" });
    const strip = swapBtn.closest(".fixed");
    expect(strip?.className).toContain("left-16");
    await userEvent.click(swapBtn);
    expect(strip?.className).toContain("right-3");
  });

  it("centers the bottom dock with inset-x-0 flex wrapper instead of transform translate", () => {
    render(
      <StudioMeet
        jobId="job-123"
        live
        you="c1"
        peers={peers}
        messages={[]}
        rtcPeers={{}}
        incomingSignal={null}
        onSendChat={vi.fn()}
        onRtcState={vi.fn()}
        onRtcSignal={vi.fn()}
      />,
    );
    const micBtn = screen.getByTitle("Voice (Micro)");
    const dock = micBtn.parentElement;
    const wrapper = dock?.parentElement;
    expect(wrapper?.className).toContain("inset-x-0");
    expect(wrapper?.className).toContain("justify-center");
    expect(dock?.className).not.toContain("-translate-x-1/2");
    expect(dock?.className).not.toContain("left-1/2");
  });
});
