import os
import torch
import librosa
import numpy as np
import soundfile as sf
import faiss
from huggingface_hub import hf_hub_download
from transformers import HubertModel

# Автоскачивание системных моделей RVC при первом запуске
def download_base_models():
    os.makedirs("assets", exist_ok=True)
    rmvpe_path = os.path.join("assets", "rmvpe.pt")
    if not os.path.exists(rmvpe_path):
        hf_hub_download(
            repo_id="lj1995/VoiceConversionWebUI",
            filename="rmvpe.pt",
            local_dir="assets"
        )
    return rmvpe_path

class CleanRVC:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.is_half = self.device == "cuda"
        download_base_models()
        # Загружаем HuBERT через transformers вместо сломанного fairseq
        self.hubert = HubertModel.from_pretrained("lengyue233/content-vec-best").to(self.device)
        if self.is_half:
            self.hubert = self.hubert.half()
        self.hubert.eval()
        self.current_pth = None
        self.net_g = None
        self.tgt_sr = 40000

    def load_model(self, pth_path):
        if self.current_pth == pth_path and self.net_g is not None:
            return
        cpt = torch.load(pth_path, map_location="cpu", weights_only=False)
        self.tgt_sr = cpt["config"][-1]
        self.current_pth = pth_path
        # Загружаем архитектуру генератора из официального легкого модуля
        from rvc_arch import SynthesizerTrnMs768NSFsid
        cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
        self.net_g = SynthesizerTrnMs768NSFsid(*cpt["config"], is_half=self.is_half)
        del self.net_g.enc_q
        self.net_g.load_state_dict(cpt["weight"], strict=False)
        self.net_g.eval().to(self.device)
        if self.is_half:
            self.net_g = self.net_g.half()

    def convert(self, input_audio, pth_path, index_path=None, pitch=0, index_rate=0.75, output_path="output.wav"):
        self.load_model(pth_path)
        audio, sr = librosa.load(input_audio, sr=16000, mono=True)
        audio_tensor = torch.from_numpy(audio).unsqueeze(0).to(self.device)
        if self.is_half:
            audio_tensor = audio_tensor.half()

        with torch.no_grad():
            feats = self.hubert(audio_tensor)[0]
            if index_path and os.path.exists(index_path) and index_rate > 0:
                npy = feats[0].cpu().numpy().astype("float32")
                index = faiss.read_index(index_path)
                score, ix = index.search(npy, k=8)
                weight = np.square(1 / score)
                weight /= weight.sum(axis=1, keepdims=True)
                npy = np.sum(index.reconstruct_n(ix.ravel(), ix.shape[0] * ix.shape[1]).reshape(ix.shape[0], ix.shape[1], -1) * np.expand_dims(weight, axis=2), axis=1)
                if self.is_half:
                    npy = npy.astype("float16")
                feats = torch.from_numpy(npy).unsqueeze(0).to(self.device) * index_rate + (1 - index_rate) * feats

            feats = torch.nn.functional.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
            p_len = torch.tensor([feats.shape[1]], device=self.device, dtype=torch.long)
            
            # Базовый расчет высоты тона (F0)
            f0 = librosa.yin(audio, fmin=50, fmax=1100, sr=16000, frame_length=1024, hop_length=160)
            f0 = f0 * (2 ** (pitch / 12))
            f0 = np.interp(np.linspace(0, len(f0), feats.shape[1]), np.arange(len(f0)), f0)
            
            f0_coarse = np.rint(1127 * np.log(1 + f0 / 700) / 1127 * 255).clip(1, 255)
            pitch_coarse = torch.from_numpy(f0_coarse).unsqueeze(0).long().to(self.device)
            pitch_fine = torch.from_numpy(f0).unsqueeze(0).float().to(self.device)
            sid = torch.tensor([0], device=self.device, dtype=torch.long)

            audio_out = self.net_g.infer(feats, p_len, pitch_coarse, pitch_fine, sid)[0][0, 0].data.cpu().float().numpy()

        sf.write(output_path, audio_out, self.tgt_sr)
        return output_path
