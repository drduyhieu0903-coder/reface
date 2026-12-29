import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { StudioMeet } from "@/features/studio/studio-meet";
import type { Peer } from "@/features/collab";

class FakePeerConnection {
  static instances: FakePeerConnection[] = [];
  connectionState = "new";
  iceConnectionState = "new";
  signalingState = "stable";
  remoteDescription: RTCSessionDescription | null = null;
  onicecandidate: ((e: RTCPeerConnectionIceEvent) => void) | null = null;
  ontrack: ((e: RTCTrackEvent) => void) | null = null;
  onconnectionstatechange: (() => void) | null = null;
  oniceconnectionstatechange: (() => void) | null = null;
  onsignalingstatechange: (() => void) | null = null;
  receivedCandidates: RTCIceCandidateInit[] = [];
  constructor() { FakePeerConnection.instances.push(this); }
  addTransceiver() {
    return { direction: "recvonly", receiver: { track: { kind: "audio" } }, sender: { track: null, replaceTrack: async () => {} } };
  }
  getTransceivers() { return []; }
  addTrack() {}
  async createOffer() { return { type: "offer", sdp: "v=0" }; }
  async createAnswer() { return { type: "answer", sdp: "v=0" }; }
  async setLocalDescription() {}
  async setRemoteDescription(desc: RTCSessionDescription) { this.remoteDescription = desc; }
  async addIceCandidate(cand: RTCIceCandidate) { this.receivedCandidates.push(cand as unknown as RTCIceCandidateInit); }
  restartIce() {}
  close() { this.connectionState = "closed"; }
}

beforeEach(() => {
  FakePeerConnection.instances = [];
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
    expect(strip?.className).toContain("sm:left-20");
    await userEvent.click(swapBtn);
    expect(strip?.className).toContain("sm:right-48");
  });

  it("switches between floating video strip and expanded Google Meet/Zalo grid", async () => {
    render(
      <StudioMeet
        jobId="job-123"
        live
        you="c1"
        peers={peers}
        messages={[]}
        rtcPeers={{ c2: { audio: true, video: true } }}
        incomingSignal={null}
        onSendChat={vi.fn()}
        onRtcState={vi.fn()}
        onRtcSignal={vi.fn()}
        overlayMode="stage"
      />,
    );

    const expandBtn = screen.getByRole("button", { name: "Phóng to lưới video" });
    expect(expandBtn.closest(".absolute")).not.toBeNull();
    await userEvent.click(expandBtn);
    expect(screen.getByText(/Hội chẩn video trực tiếp/i)).toBeVisible();
    await userEvent.click(screen.getByRole("button", { name: "Quay lại 3D" }));
    expect(screen.queryByText(/Hội chẩn video trực tiếp/i)).toBeNull();
  });

  it("binds a fresh MediaStream when enabling camera after joining mic-only", async () => {
    const audioTrack = { id: "a1", kind: "audio", readyState: "live", enabled: true, stop: vi.fn(), addEventListener: vi.fn(), removeEventListener: vi.fn() };
    const videoTrack = { id: "v1", kind: "video", readyState: "live", enabled: true, stop: vi.fn(), addEventListener: vi.fn(), removeEventListener: vi.fn() };
    class FakeMediaStream {
      tracks: typeof audioTrack[];
      constructor(tracks: typeof audioTrack[] = []) { this.tracks = [...tracks]; }
      getTracks() { return this.tracks; }
      getAudioTracks() { return this.tracks.filter((t) => t.kind === "audio"); }
      getVideoTracks() { return this.tracks.filter((t) => t.kind === "video"); }
    }
    vi.stubGlobal("MediaStream", FakeMediaStream);
    const getUserMedia = vi.fn()
      .mockResolvedValueOnce(new FakeMediaStream([audioTrack]))
      .mockResolvedValueOnce(new FakeMediaStream([videoTrack]));
    Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: { getUserMedia } });
    const onRtcState = vi.fn();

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
        onRtcState={onRtcState}
        onRtcSignal={vi.fn()}
      />,
    );

    await userEvent.click(screen.getByTitle("Voice (Micro)"));
    expect(onRtcState).toHaveBeenLastCalledWith(true, true, false);
    const videoEl = document.querySelector("video") as HTMLVideoElement & { srcObject: FakeMediaStream | null };
    const firstStream = videoEl.srcObject;
    expect(firstStream?.getVideoTracks()).toHaveLength(0);

    await userEvent.click(screen.getByTitle("Webcam"));
    expect(onRtcState).toHaveBeenLastCalledWith(true, true, true);
    expect(videoEl.srcObject).not.toBe(firstStream);
    expect(videoEl.srcObject?.getVideoTracks()).toHaveLength(1);
    expect(videoEl.className).toContain("opacity-100");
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

  it("delivers burst answer + ICE candidates strictly FIFO via signalBusRef without dropping any", async () => {
    const busRef = { current: null as ((sig: { seq: number; from: string; kind: "offer" | "answer" | "candidate" | "leave"; payload: Record<string, unknown> | null }) => void) | null };
    const onRtcSignal = vi.fn();
    render(
      <StudioMeet
        jobId="job-123"
        live
        you="c1"
        peers={peers}
        messages={[]}
        rtcPeers={{ c2: { audio: true, video: true } }}
        signalBusRef={busRef}
        onSendChat={vi.fn()}
        onRtcState={vi.fn()}
        onRtcSignal={onRtcSignal}
      />,
    );

    expect(FakePeerConnection.instances).toHaveLength(1);
    const pc = FakePeerConnection.instances[0];
    expect(busRef.current).not.toBeNull();

    // Fire answer + 5 candidates synchronously in the same JS turn (previously React batching dropped answer + 4 candidates!)
    busRef.current!({ seq: 1, from: "c2", kind: "answer", payload: { type: "answer", sdp: "v=0\r\n" } });
    for (let i = 1; i <= 5; i++) {
      busRef.current!({ seq: 1 + i, from: "c2", kind: "candidate", payload: { candidate: `cand-${i}`, sdpMid: "0", sdpMLineIndex: 0 } });
    }

    await vi.waitFor(() => {
      expect(pc.remoteDescription).toMatchObject({ type: "answer", sdp: "v=0\r\n" });
      expect(pc.receivedCandidates).toHaveLength(5);
    });
  });

  it("removes third-party Jitsi Meet and provides surgical plan board and persistent model switcher", async () => {
    const onAddPlan = vi.fn();
    const onUpdatePlan = vi.fn();
    const onSwitchModel = vi.fn();
    render(
      <StudioMeet
        jobId="job-face"
        live
        you="c1"
        peers={peers}
        messages={[]}
        planItems={[
          {
            id: 1,
            conn: "c2",
            name: "BS Khách",
            color: "#10b981",
            role: "viewer",
            phase: "osteotomy",
            text: "Cắt Le Fort I tiến 4mm",
            status: "proposed",
            model_label: "CBCT Hàm Mặt",
            at: "2026-12-22T12:00:00Z",
          },
        ]}
        onAddPlan={onAddPlan}
        onUpdatePlan={onUpdatePlan}
        primaryModelTitle="Facial Scan"
        activeModel={{ job_id: "job-cbct", title: "CBCT Hàm Mặt" }}
        availableModels={[
          { id: "job-face", title: "Facial Scan" },
          { id: "job-cbct", title: "CBCT Hàm Mặt", subtitle: "Mô hình 3D (CBCT / IOS / Scan)" },
        ]}
        onSwitchModel={onSwitchModel}
        rtcPeers={{}}
        onSendChat={vi.fn()}
        onRtcState={vi.fn()}
        onRtcSignal={vi.fn()}
        canModerate
      />,
    );

    // Third-party Jitsi login button is completely removed
    expect(screen.queryByRole("button", { name: /^Meet$/i })).toBeNull();

    // Surgical plan tab
    await userEvent.click(screen.getByRole("button", { name: "Kế hoạch phẫu thuật" }));
    expect(screen.getByText("Cắt Le Fort I tiến 4mm")).toBeVisible();
    await userEvent.click(screen.getByRole("button", { name: /Đề xuất/i }));
    expect(onUpdatePlan).toHaveBeenCalledWith(1, { status: "approved" });

    await userEvent.type(screen.getByPlaceholderText(/Nhập bước mổ/i), "Đặt nẹp chữ L hai bên");
    await userEvent.click(screen.getByRole("button", { name: "Ghi vào kế hoạch" }));
    expect(onAddPlan).toHaveBeenCalledWith("osteotomy", "Đặt nẹp chữ L hai bên", "CBCT Hàm Mặt");

    // Multi-model switcher without leaving the meeting
    await userEvent.click(screen.getByRole("button", { name: "Chuyển mô hình 3D" }));
    await userEvent.click(screen.getByRole("button", { name: /Facial Scan/i }));
    expect(onSwitchModel).toHaveBeenCalledWith("job-face", "Facial Scan");
  });

  it("uses phone bottom-sheet layout, 16px mobile inputs, and hides screen share when unsupported", async () => {
    render(
      <StudioMeet
        jobId="job-123"
        live
        you="c1"
        peers={peers}
        messages={[]}
        rtcPeers={{}}
        onSendChat={vi.fn()}
        onRtcState={vi.fn()}
        onRtcSignal={vi.fn()}
      />,
    );

    // jsdom has no getDisplayMedia, matching iOS Safari mobile behavior
    expect(screen.queryByRole("button", { name: /Chia sẻ màn hình/i })).toBeNull();

    await userEvent.click(screen.getByTitle("Chat hội chẩn"));
    const input = screen.getByPlaceholderText(/Nhập tin nhắn/i);
    expect(input.className).toContain("text-base");
    expect(input.className).toContain("sm:text-xs");
    const sheet = input.closest("form")?.parentElement;
    expect(sheet?.className).toContain("inset-x-2");
    expect(sheet?.className).toContain("sm:right-3");
  });

  it("syncs remote audio/video from getReceivers without display:none on audio sink", async () => {
    const rAudio = { id: "ra1", kind: "audio", readyState: "live", enabled: true, addEventListener: vi.fn(), removeEventListener: vi.fn() };
    const rVideo = { id: "rv1", kind: "video", readyState: "live", enabled: true, addEventListener: vi.fn(), removeEventListener: vi.fn() };
    class FakeMediaStream {
      tracks: typeof rAudio[];
      constructor(tracks: typeof rAudio[] = []) { this.tracks = [...tracks]; }
      getTracks() { return this.tracks; }
      getAudioTracks() { return this.tracks.filter((t) => t.kind === "audio"); }
      getVideoTracks() { return this.tracks.filter((t) => t.kind === "video"); }
      addEventListener() {}
      removeEventListener() {}
    }
    vi.stubGlobal("MediaStream", FakeMediaStream);
    (FakePeerConnection.prototype as unknown as { getReceivers: () => { track: typeof rAudio }[] }).getReceivers = () => [
      { track: rAudio },
      { track: rVideo },
    ];
    const busRef = { current: null as ((sig: { seq: number; from: string; kind: "offer" | "answer" | "candidate" | "leave"; payload: Record<string, unknown> | null }) => void) | null };

    render(
      <StudioMeet
        jobId="job-123"
        live
        you="c1"
        peers={peers}
        messages={[]}
        rtcPeers={{ c2: { audio: true, video: true } }}
        signalBusRef={busRef}
        onSendChat={vi.fn()}
        onRtcState={vi.fn()}
        onRtcSignal={vi.fn()}
      />,
    );

    // Fire answer without triggering ontrack (simulates Safari/WebKit recvonly -> sendrecv upgrade)
    busRef.current!({ seq: 1, from: "c2", kind: "answer", payload: { type: "answer", sdp: "v=0\r\n" } });

    await vi.waitFor(() => {
      const audioEl = document.querySelector("audio") as HTMLAudioElement | null;
      const videoEl = document.querySelector("video") as (HTMLVideoElement & { srcObject: FakeMediaStream | null }) | null;
      expect(audioEl).not.toBeNull();
      expect(audioEl?.className).not.toContain("hidden");
      expect(videoEl?.srcObject?.getVideoTracks()).toHaveLength(1);
      expect(screen.getByText(/Đang nhận hình ảnh/i)).toBeVisible();
    });

    const videoEl = document.querySelector("video") as HTMLVideoElement;
    Object.defineProperty(videoEl, "videoWidth", { configurable: true, value: 640 });
    Object.defineProperty(videoEl, "videoHeight", { configurable: true, value: 480 });
    videoEl.dispatchEvent(new Event("loadeddata"));

    await vi.waitFor(() => {
      expect(videoEl.className).toContain("opacity-100");
    });

    delete (FakePeerConnection.prototype as unknown as { getReceivers?: unknown }).getReceivers;
  });

  it("retries camera with unconstrained video when facingMode fails on tablets/phones", async () => {
    const audioTrack = { id: "a1", kind: "audio", readyState: "live", enabled: true, stop: vi.fn(), addEventListener: vi.fn(), removeEventListener: vi.fn() };
    const videoTrack = { id: "v1", kind: "video", readyState: "live", enabled: true, stop: vi.fn(), addEventListener: vi.fn(), removeEventListener: vi.fn() };
    class FakeMediaStream {
      tracks: typeof audioTrack[];
      constructor(tracks: typeof audioTrack[] = []) { this.tracks = [...tracks]; }
      getTracks() { return this.tracks; }
      getAudioTracks() { return this.tracks.filter((t) => t.kind === "audio"); }
      getVideoTracks() { return this.tracks.filter((t) => t.kind === "video"); }
      addEventListener() {}
      removeEventListener() {}
    }
    vi.stubGlobal("MediaStream", FakeMediaStream);
    const getUserMedia = vi.fn()
      .mockRejectedValueOnce(new DOMException("constraint", "OverconstrainedError"))
      .mockResolvedValueOnce(new FakeMediaStream([audioTrack, videoTrack]));
    Object.defineProperty(navigator, "mediaDevices", { configurable: true, value: { getUserMedia } });
    const onRtcState = vi.fn();

    render(
      <StudioMeet
        jobId="job-123"
        live
        you="g_guest1"
        peers={peers}
        messages={[]}
        rtcPeers={{}}
        onSendChat={vi.fn()}
        onRtcState={onRtcState}
        onRtcSignal={vi.fn()}
      />,
    );

    await userEvent.click(screen.getByTitle("Webcam"));
    expect(getUserMedia).toHaveBeenCalledTimes(2);
    expect(onRtcState).toHaveBeenLastCalledWith(true, true, true);
  });

  it("shows fallback status instead of black screen on ICE failure and renders 5G relay video", async () => {
    const relayRef = { current: null as ((pkt: { from: string; kind: "video" | "audio"; data: string; sr?: number }) => void) | null };
    const rVideo = { id: "rv-fail", kind: "video", readyState: "live", enabled: true, addEventListener: vi.fn(), removeEventListener: vi.fn() };
    class FakeMediaStream {
      tracks: typeof rVideo[];
      constructor(tracks: typeof rVideo[] = []) { this.tracks = [...tracks]; }
      getTracks() { return this.tracks; }
      getAudioTracks() { return this.tracks.filter((t) => t.kind === "audio"); }
      getVideoTracks() { return this.tracks.filter((t) => t.kind === "video"); }
      addEventListener() {}
      removeEventListener() {}
    }
    vi.stubGlobal("MediaStream", FakeMediaStream);
    (FakePeerConnection.prototype as unknown as { getReceivers: () => { track: typeof rVideo }[] }).getReceivers = () => [
      { track: rVideo },
    ];

    render(
      <StudioMeet
        jobId="job-123"
        live
        you="c1"
        peers={peers}
        messages={[]}
        rtcPeers={{ c2: { audio: true, video: true } }}
        relayBusRef={relayRef}
        onSendChat={vi.fn()}
        onRtcState={vi.fn()}
        onRtcSignal={vi.fn()}
        onRtcRelay={vi.fn()}
      />,
    );

    const pc = FakePeerConnection.instances[0];
    // Simulate failed ICE after 1 restart attempt
    pc.connectionState = "failed";
    pc.iceConnectionState = "failed";
    pc.onconnectionstatechange?.();
    await vi.waitFor(() => {
      pc.onconnectionstatechange?.();
      expect(screen.getByText(/Mạng chặn video trực tiếp/i)).toBeVisible();
    });
    expect(screen.getByRole("button", { name: /Thử lại/i })).toBeVisible();

    // Deliver a relayed JPEG frame over WS fallback
    const frameUrl = "data:image/jpeg;base64,/9j/4AAQSkZJRg==";
    relayRef.current!({ from: "c2", kind: "video", data: frameUrl });
    const img = await screen.findByAltText("Camera của BS Khách");
    expect(img).toHaveAttribute("src", frameUrl);
    expect(screen.getByText("Relay")).toBeVisible();

    delete (FakePeerConnection.prototype as unknown as { getReceivers?: unknown }).getReceivers;
  });

  it("keeps listen-only viewer RTCPeerConnection alive when rtcPeers updates until viewer leaves peers", async () => {
    const busRef = { current: null as ((sig: { seq: number; from: string; kind: "offer" | "answer" | "candidate" | "leave"; payload: Record<string, unknown> | null }) => void) | null };
    const onRtcSignal = vi.fn();
    const view = render(
      <StudioMeet
        jobId="job-123"
        live
        you="c1"
        peers={peers}
        messages={[]}
        rtcPeers={{}}
        signalBusRef={busRef}
        onSendChat={vi.fn()}
        onRtcState={vi.fn()}
        onRtcSignal={onRtcSignal}
      />,
    );

    // Listen-only viewer c2 (NOT in rtcPeers) sends a recvonly offer to host c1
    busRef.current!({ seq: 1, from: "c2", kind: "offer", payload: { type: "offer", sdp: "v=0\r\n" } });
    await vi.waitFor(() => {
      expect(FakePeerConnection.instances).toHaveLength(1);
      expect(onRtcSignal).toHaveBeenCalledWith("c2", "answer", expect.objectContaining({ type: "answer" }));
    });
    const viewerPc = FakePeerConnection.instances[0];
    expect(viewerPc.connectionState).not.toBe("closed");

    // Host toggles mic/cam or another peer c3 joins rtcPeers — c2 is still in `peers` so c2's PC MUST stay alive!
    view.rerender(
      <StudioMeet
        jobId="job-123"
        live
        you="c1"
        peers={peers}
        messages={[]}
        rtcPeers={{ c1: { audio: true, video: false } }}
        signalBusRef={busRef}
        onSendChat={vi.fn()}
        onRtcState={vi.fn()}
        onRtcSignal={onRtcSignal}
      />,
    );
    expect(viewerPc.connectionState).not.toBe("closed");

    // When c2 actually leaves the room (`peers`), its PC closes cleanly.
    view.rerender(
      <StudioMeet
        jobId="job-123"
        live
        you="c1"
        peers={[peers[0]]}
        messages={[]}
        rtcPeers={{ c1: { audio: true, video: false } }}
        signalBusRef={busRef}
        onSendChat={vi.fn()}
        onRtcState={vi.fn()}
        onRtcSignal={onRtcSignal}
      />,
    );
    expect(viewerPc.connectionState).toBe("closed");
  });

  it("upgrades sendonly and inactive transceivers before answering a renegotiation offer", async () => {
    const audioTr = { direction: "sendonly", stopped: false, receiver: { track: { kind: "audio" } }, sender: { track: { kind: "audio" }, replaceTrack: async () => {} } };
    const videoTr = { direction: "inactive", stopped: false, receiver: { track: { kind: "video" } }, sender: { track: null, replaceTrack: async () => {} } };
    const origGetTransceivers = FakePeerConnection.prototype.getTransceivers;
    const origCreateAnswer = FakePeerConnection.prototype.createAnswer;
    let directionsAtAnswer: string[] = [];
    FakePeerConnection.prototype.getTransceivers = () => [audioTr, videoTr] as unknown as never[];
    FakePeerConnection.prototype.createAnswer = async function () {
      directionsAtAnswer = [audioTr.direction, videoTr.direction];
      return { type: "answer", sdp: "v=0" };
    };
    const busRef = { current: null as ((sig: { seq: number; from: string; kind: "offer" | "answer" | "candidate" | "leave"; payload: Record<string, unknown> | null }) => void) | null };

    try {
      render(
        <StudioMeet
          jobId="job-123"
          live
          you="c1"
          peers={peers}
          messages={[]}
          rtcPeers={{}}
          signalBusRef={busRef}
          onSendChat={vi.fn()}
          onRtcState={vi.fn()}
          onRtcSignal={vi.fn()}
        />,
      );

      busRef.current!({ seq: 1, from: "c2", kind: "offer", payload: { type: "offer", sdp: "v=0\r\n" } });
      await vi.waitFor(() => {
        expect(directionsAtAnswer).toEqual(["sendrecv", "recvonly"]);
      });
    } finally {
      FakePeerConnection.prototype.getTransceivers = origGetTransceivers;
      FakePeerConnection.prototype.createAnswer = origCreateAnswer;
    }
  });

  it("broadcasts WS relay audio via '*' when P2P is not connected and avoids duplicate echo when WebRTC is live", async () => {
    const startSpy = vi.fn();
    let capturedProcess: ((e: { inputBuffer: { getChannelData: () => Float32Array } }) => void) | null = null;
    class FakeAudioContext {
      state = "running";
      sampleRate = 16000;
      currentTime = 1;
      destination = {};
      async resume() { this.state = "running"; }
      async close() { this.state = "closed"; }
      createGain() { return { gain: { value: 1 }, connect: vi.fn(), disconnect: vi.fn() }; }
      createMediaStreamSource() { return { connect: vi.fn(), disconnect: vi.fn() }; }
      createAnalyser() { return { fftSize: 256, frequencyBinCount: 128, connect: vi.fn(), disconnect: vi.fn(), getByteFrequencyData: vi.fn() }; }
      createScriptProcessor() {
        const node = {
          connect: vi.fn(),
          disconnect: vi.fn(),
          set onaudioprocess(fn: typeof capturedProcess) { capturedProcess = fn; },
          get onaudioprocess() { return capturedProcess; },
        };
        return node;
      }
      createBuffer(_ch: number, len: number, sr: number) {
        return { duration: len / sr, getChannelData: () => new Float32Array(len) };
      }
      createBufferSource() {
        return { buffer: null, connect: vi.fn(), start: startSpy };
      }
    }
    vi.stubGlobal("AudioContext", FakeAudioContext);

    const audioTrack = { id: "a1", kind: "audio", readyState: "live", enabled: true, muted: false, stop: vi.fn(), clone: () => ({ id: "a1-c", kind: "audio", stop: vi.fn() }), addEventListener: vi.fn(), removeEventListener: vi.fn() };
    const rAudioTrack = { id: "ra1", kind: "audio", readyState: "live", enabled: true, muted: false, stop: vi.fn(), clone: () => ({ id: "ra1-c", kind: "audio", stop: vi.fn() }), addEventListener: vi.fn(), removeEventListener: vi.fn() };
    class FakeMediaStream {
      tracks: typeof audioTrack[];
      constructor(tracks: typeof audioTrack[] = []) { this.tracks = [...tracks]; }
      getTracks() { return this.tracks; }
      getAudioTracks() { return this.tracks.filter((t) => t.kind === "audio"); }
      getVideoTracks() { return []; }
      addEventListener() {}
      removeEventListener() {}
    }
    vi.stubGlobal("MediaStream", FakeMediaStream);
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue(new FakeMediaStream([audioTrack])) },
    });

    const onRtcRelay = vi.fn();
    const relayRef = { current: null as ((pkt: { from: string; kind: "video" | "audio"; data: string; sr?: number }) => void) | null };
    const busRef = { current: null as ((sig: { seq: number; from: string; kind: "offer" | "answer" | "candidate" | "leave"; payload: Record<string, unknown> | null }) => void) | null };

    render(
      <StudioMeet
        jobId="job-123"
        live
        you="c1"
        peers={peers}
        messages={[]}
        rtcPeers={{ c2: { audio: true, video: false } }}
        signalBusRef={busRef}
        relayBusRef={relayRef}
        onSendChat={vi.fn()}
        onRtcState={vi.fn()}
        onRtcSignal={vi.fn()}
        onRtcRelay={onRtcRelay}
      />,
    );

    // 1. Receiving relay audio while P2P is NOT connected plays via AudioContext
    const pcmBytes = new Uint8Array(8);
    const pcmB64 = btoa(String.fromCharCode(...pcmBytes));
    relayRef.current!({ from: "c2", kind: "audio", data: pcmB64, sr: 16000 });
    expect(startSpy).toHaveBeenCalledTimes(1);

    // 2. Host joins with mic; ICE enters reconnecting -> immediately broadcasts relay via "*"
    await userEvent.click(screen.getByTitle("Voice (Micro)"));
    const pc = FakePeerConnection.instances[0];
    pc.connectionState = "disconnected";
    pc.iceConnectionState = "disconnected";
    pc.onconnectionstatechange?.();
    await vi.waitFor(() => expect(capturedProcess).not.toBeNull());
    capturedProcess!({ inputBuffer: { getChannelData: () => new Float32Array(2048) } });
    expect(onRtcRelay).toHaveBeenCalledWith("*", "audio", expect.any(String), 16000);

    // 3. Once WebRTC connects AND `<audio>` is actively playing unmuted live track, relay skips duplicate playback
    pc.connectionState = "connected";
    pc.iceConnectionState = "connected";
    pc.ontrack?.({ track: rAudioTrack, streams: [new FakeMediaStream([rAudioTrack])] } as unknown as RTCTrackEvent);
    pc.onconnectionstatechange?.();
    await vi.waitFor(() => expect(document.querySelector("audio")).not.toBeNull());
    const audioEl = document.querySelector("audio") as HTMLAudioElement;
    Object.defineProperty(audioEl, "paused", { configurable: true, value: false });
    audioEl.muted = false;
    relayRef.current!({ from: "c2", kind: "audio", data: pcmB64, sr: 16000 });
    expect(startSpy).toHaveBeenCalledTimes(1);
    vi.unstubAllGlobals();
  });

  it("streams Viewer mic immediately over the single shared AudioContext even when one-way P2P is already connected", async () => {
    let audioCtxConstructions = 0;
    let capturedProcess: ((e: { inputBuffer: { getChannelData: () => Float32Array } }) => void) | null = null;
    class FakeAudioContext {
      state = "running";
      sampleRate = 16000;
      currentTime = 1;
      destination = {};
      onstatechange: (() => void) | null = null;
      constructor() { audioCtxConstructions += 1; }
      async resume() { this.state = "running"; }
      async close() { this.state = "closed"; }
      createGain() { return { gain: { value: 1 }, connect: vi.fn(), disconnect: vi.fn() }; }
      createMediaStreamSource() { return { connect: vi.fn(), disconnect: vi.fn() }; }
      createAnalyser() { return { fftSize: 256, frequencyBinCount: 128, connect: vi.fn(), disconnect: vi.fn(), getByteFrequencyData: vi.fn() }; }
      createScriptProcessor() {
        return {
          connect: vi.fn(),
          disconnect: vi.fn(),
          set onaudioprocess(fn: typeof capturedProcess) { capturedProcess = fn; },
          get onaudioprocess() { return capturedProcess; },
        };
      }
      createBuffer(_ch: number, len: number, sr: number) {
        return { duration: len / sr, getChannelData: () => new Float32Array(len) };
      }
      createBufferSource() {
        return { buffer: null, connect: vi.fn(), start: vi.fn() };
      }
    }
    vi.stubGlobal("AudioContext", FakeAudioContext);

    const micTrack = { id: "g-a1", kind: "audio", readyState: "live", enabled: true, muted: false, stop: vi.fn(), clone: () => ({ id: "g-a1-c", kind: "audio", stop: vi.fn() }), addEventListener: vi.fn(), removeEventListener: vi.fn() };
    class FakeMediaStream {
      tracks: typeof micTrack[];
      constructor(tracks: typeof micTrack[] = []) { this.tracks = [...tracks]; }
      getTracks() { return this.tracks; }
      getAudioTracks() { return this.tracks.filter((t) => t.kind === "audio"); }
      getVideoTracks() { return []; }
      addEventListener() {}
      removeEventListener() {}
    }
    vi.stubGlobal("MediaStream", FakeMediaStream);
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue(new FakeMediaStream([micTrack])) },
    });

    const onRtcRelay = vi.fn();
    render(
      <StudioMeet
        jobId="job-123"
        live
        you="g_guest1"
        peers={[
          { conn: "c1", name: "Host", color: "#2563eb", role: "owner" },
          { conn: "g_guest1", name: "Guest", color: "#10b981", role: "viewer" },
        ]}
        messages={[]}
        rtcPeers={{ c1: { audio: true, video: false } }}
        onSendChat={vi.fn()}
        onRtcState={vi.fn()}
        onRtcSignal={vi.fn()}
        onRtcRelay={onRtcRelay}
      />,
    );

    // One-way Host -> Guest P2P is already connected BEFORE guest enables Mic
    const pc = FakePeerConnection.instances[0];
    pc.connectionState = "connected";
    pc.iceConnectionState = "connected";
    pc.onconnectionstatechange?.();

    await userEvent.click(screen.getByTitle("Voice (Micro)"));
    await vi.waitFor(() => expect(capturedProcess).not.toBeNull());
    // Must reuse the single shared AudioContext instead of spawning a second suspended context inside a timer
    expect(audioCtxConstructions).toBe(1);

    const speech = new Float32Array(2048);
    speech[10] = 0.25;
    capturedProcess!({ inputBuffer: { getChannelData: () => speech } });
    expect(onRtcRelay).toHaveBeenCalledWith("*", "audio", expect.any(String), 16000);
    vi.unstubAllGlobals();
  });

  it("binds audio-only MediaStream in RemoteAudioSink and does not suppress Viewer relay on Firefox sendonly/stalled playout", async () => {
    const startSpy = vi.fn();
    class FakeAudioContext {
      state = "running";
      sampleRate = 16000;
      currentTime = 1;
      destination = {};
      onstatechange: (() => void) | null = null;
      async resume() { this.state = "running"; }
      async close() { this.state = "closed"; }
      createGain() { return { gain: { value: 1 }, connect: vi.fn(), disconnect: vi.fn() }; }
      createMediaStreamSource() { return { connect: vi.fn(), disconnect: vi.fn() }; }
      createAnalyser() { return { fftSize: 256, frequencyBinCount: 128, connect: vi.fn(), disconnect: vi.fn(), getByteFrequencyData: vi.fn() }; }
      createBuffer(_ch: number, len: number, sr: number) {
        return { duration: len / sr, getChannelData: () => new Float32Array(len) };
      }
      createBufferSource() {
        return { buffer: null, connect: vi.fn(), start: startSpy };
      }
    }
    vi.stubGlobal("AudioContext", FakeAudioContext);

    const rAudio = { id: "ra-ff", kind: "audio", readyState: "live", enabled: true, muted: false, clone: () => ({ id: "ra-ff-c", kind: "audio", stop: vi.fn() }), addEventListener: vi.fn(), removeEventListener: vi.fn() };
    const rVideo = { id: "rv-ff", kind: "video", readyState: "live", enabled: true, muted: false, addEventListener: vi.fn(), removeEventListener: vi.fn() };
    class FakeMediaStream {
      tracks: Array<typeof rAudio | typeof rVideo>;
      constructor(tracks: Array<typeof rAudio | typeof rVideo> = []) { this.tracks = [...tracks]; }
      getTracks() { return this.tracks; }
      getAudioTracks() { return this.tracks.filter((t) => t.kind === "audio"); }
      getVideoTracks() { return this.tracks.filter((t) => t.kind === "video"); }
      addEventListener() {}
      removeEventListener() {}
    }
    vi.stubGlobal("MediaStream", FakeMediaStream);

    const audioTr = { direction: "sendonly", currentDirection: "sendonly", stopped: false, receiver: { track: rAudio }, sender: { track: null, replaceTrack: async () => {} } };
    const videoTr = { direction: "recvonly", currentDirection: "recvonly", stopped: false, receiver: { track: rVideo }, sender: { track: null, replaceTrack: async () => {} } };
    const origGetTransceivers = FakePeerConnection.prototype.getTransceivers;
    FakePeerConnection.prototype.getTransceivers = () => [audioTr, videoTr] as unknown as never[];
    const relayRef = { current: null as ((pkt: { from: string; kind: "video" | "audio"; data: string; sr?: number }) => void) | null };

    try {
      render(
        <StudioMeet
          jobId="job-123"
          live
          you="c1"
          peers={peers}
          messages={[]}
          rtcPeers={{ c2: { audio: true, video: false } }}
          relayBusRef={relayRef}
          onSendChat={vi.fn()}
          onRtcState={vi.fn()}
          onRtcSignal={vi.fn()}
          onRtcRelay={vi.fn()}
        />,
      );

      const pc = FakePeerConnection.instances[0];
      pc.connectionState = "connected";
      pc.iceConnectionState = "connected";
      pc.ontrack?.({ track: rAudio, streams: [new FakeMediaStream([rAudio, rVideo])] } as unknown as RTCTrackEvent);
      pc.onconnectionstatechange?.();

      await vi.waitFor(() => expect(document.querySelector("audio")).not.toBeNull());
      const audioEl = document.querySelector("audio") as HTMLAudioElement & { srcObject: FakeMediaStream | null };
      // Audio sink MUST contain ONLY audio tracks (never a dead/muted video track)
      expect(audioEl.srcObject?.getAudioTracks()).toHaveLength(1);
      expect(audioEl.srcObject?.getVideoTracks()).toHaveLength(0);

      Object.defineProperty(audioEl, "paused", { configurable: true, value: false });
      Object.defineProperty(audioEl, "currentTime", { configurable: true, value: 0 });
      audioEl.muted = false;
      const pcmB64 = btoa(String.fromCharCode(...new Uint8Array(8)));

      // 1. currentDirection is "sendonly" -> MUST play relay audio from Viewer
      relayRef.current!({ from: "c2", kind: "audio", data: pcmB64, sr: 16000 });
      expect(startSpy).toHaveBeenCalledTimes(1);

      // 2. currentDirection upgraded to "sendrecv" but currentTime is still 0 -> MUST still play relay audio
      audioTr.currentDirection = "sendrecv";
      relayRef.current!({ from: "c2", kind: "audio", data: pcmB64, sr: 16000 });
      expect(startSpy).toHaveBeenCalledTimes(2);

      // 3. Real playout progress (currentTime > 0.05) -> NOW deduplicate relay audio
      Object.defineProperty(audioEl, "currentTime", { configurable: true, value: 0.5 });
      relayRef.current!({ from: "c2", kind: "audio", data: pcmB64, sr: 16000 });
      expect(startSpy).toHaveBeenCalledTimes(2);
    } finally {
      FakePeerConnection.prototype.getTransceivers = origGetTransceivers;
      vi.unstubAllGlobals();
    }
  });
});
