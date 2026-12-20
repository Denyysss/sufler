const { contextBridge, ipcRenderer } = require("electron");

function on(channel) {
  return (cb) => {
    const fn = (_e, payload) => cb(payload);
    ipcRenderer.on(channel, fn);
    return () => ipcRenderer.removeListener(channel, fn);
  };
}

contextBridge.exposeInMainWorld("sufler", {
  invoke: (channel, ...args) => ipcRenderer.invoke(channel, ...args),
  onState: on("sufler:state"),
  onLevels: on("sufler:levels"),
  onCapture: on("sufler:capture"),
  onScroll: on("sufler:scroll"),
  onAutoScroll: on("sufler:autoscroll"),
  onVoiceSpeech: on("sufler:voice-speech"),
  onPickerInit: on("sufler:picker-init"),
  sendAudio: (m) => ipcRenderer.send("sufler:audio", m),
  sendLevel: (m) => ipcRenderer.send("sufler:level", m),
  sendAudioStatus: (m) => ipcRenderer.send("sufler:audio-status", m),
  setOverlayMouseIgnore: (ignore) => ipcRenderer.send("sufler:overlay-mouse-ignore", ignore),
  overlayDrag: (m) => ipcRenderer.send("sufler:overlay-drag", m),
});
