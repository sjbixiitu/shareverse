from typing import Any, Dict, List, Tuple

import torch
from diffusers import (
    AutoencoderKLCogVideoX,
    CogVideoXDPMScheduler,
)
from diffusers.models.embeddings import get_3d_rotary_pos_embed
from PIL import Image
from numpy import dtype
from transformers import AutoTokenizer, T5EncoderModel
from typing_extensions import override

from finetune.schemas import Components
from finetune.trainer import Trainer
from finetune.utils import unwrap_model
from einops import rearrange
from ..utils import register

import rootutils
rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from shareverse.models.transformers.cogvideox_transformer_3d import (
    CogVideoXTransformer3DModel,
)
from shareverse.pipelines.cogvideo.pipeline_cogvideox_image2video import (
    CogVideoXImageToVideoPipeline,
)

class CogVideoXI2VLoraTrainer(Trainer):
    UNLOAD_LIST = ["text_encoder"]

    @override
    def load_components(self) -> Dict[str, Any]:
        components = Components()
        model_path = str(self.args.model_path)

        components.pipeline_cls = CogVideoXImageToVideoPipeline

        components.tokenizer = AutoTokenizer.from_pretrained(model_path, subfolder="tokenizer")

        components.text_encoder = T5EncoderModel.from_pretrained(
            model_path, subfolder="text_encoder"
        )

        components.transformer = CogVideoXTransformer3DModel.from_pretrained(
            model_path, subfolder="transformer"
        )

        components.vae = AutoencoderKLCogVideoX.from_pretrained(model_path, subfolder="vae")

        components.scheduler = CogVideoXDPMScheduler.from_pretrained(
            model_path, subfolder="scheduler"
        )

        return components

    @override
    def initialize_pipeline(self) -> CogVideoXImageToVideoPipeline:
        pipe = CogVideoXImageToVideoPipeline(
            tokenizer=self.components.tokenizer,
            text_encoder=self.components.text_encoder,
            vae=self.components.vae,
            transformer=unwrap_model(self.accelerator, self.components.transformer),
            scheduler=self.components.scheduler,
        )
        return pipe

    @override
    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        # shape of input video: [B, C, F, H, W]
        vae = self.components.vae
        video = video.to(vae.device, dtype=vae.dtype)

        front_frames = video[:, :, :-4, ...]
        last_4_frames = video[:, :, -4:, ...]

        front_latent_dist = vae.encode(front_frames).latent_dist
        front_latent = front_latent_dist.sample() * vae.config.scaling_factor

        zero_frame = torch.zeros_like(last_4_frames[:, :, :1, ...])
        padded_frames = torch.cat([zero_frame, last_4_frames], dim=2)

        padded_latent_dist = vae.encode(padded_frames).latent_dist
        padded_latent = padded_latent_dist.sample() * vae.config.scaling_factor

        latent = torch.cat([front_latent, padded_latent[:, :, 1:, ...]], dim=2)

        return latent

    @override
    def encode_text(self, prompt: str) -> torch.Tensor:
        prompt_token_ids = self.components.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.state.transformer_config.max_text_seq_length,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        prompt_token_ids = prompt_token_ids.input_ids
        prompt_embedding = self.components.text_encoder(
            prompt_token_ids.to(self.accelerator.device)
        )[0]
        return prompt_embedding

    @override
    def collate_fn(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        ret = {"encoded_videos_1": [], "encoded_videos_2": [], "prompt_embedding": [], "images_1": [], "images_2": [], "cameras_1": [], "cameras_2": []}

        for sample in samples:
            encoded_video_1 = sample["encoded_video_1"]
            encoded_video_2 = sample["encoded_video_2"]
            prompt_embedding = sample["prompt_embedding"]
            image_1 = sample["image_1"]
            image_2 = sample["image_2"]
            camera_1 = sample["camera_1"]
            camera_2 = sample["camera_2"]

            ret["encoded_videos_1"].append(encoded_video_1)
            ret["encoded_videos_2"].append(encoded_video_2)
            ret["prompt_embedding"].append(prompt_embedding)
            ret["images_1"].append(image_1)
            ret["images_2"].append(image_2)
            ret["cameras_1"].append(camera_1)
            ret["cameras_2"].append(camera_2)

        ret["encoded_videos_1"] = torch.stack(ret["encoded_videos_1"])
        ret["encoded_videos_2"] = torch.stack(ret["encoded_videos_2"])
        ret["prompt_embedding"] = torch.stack(ret["prompt_embedding"])
        ret["images_1"] = torch.stack(ret["images_1"])
        ret["images_2"] = torch.stack(ret["images_2"])
        ret["cameras_1"] = torch.stack(ret["cameras_1"])
        ret["cameras_2"] = torch.stack(ret["cameras_2"])

        return ret

    @override
    def compute_loss(self, batch) -> torch.Tensor:
        prompt_embedding = batch["prompt_embedding"]
        latent_1 = batch["encoded_videos_1"]
        latent_2 = batch["encoded_videos_2"]
        images_1 = batch["images_1"]
        images_2 = batch["images_2"]
        camera_1 = batch["cameras_1"]
        camera_2 = batch["cameras_2"]
        # Shape of prompt_embedding: [B, seq_len, hidden_size]
        # Shape of latent: [B, C, F, H, W]
        # Shape of images: [B, C, H, W]
        

        patch_size_t = self.state.transformer_config.patch_size_t
        if patch_size_t is not None:
            ncopy = latent.shape[2] % patch_size_t
            # Copy the first frame ncopy times to match patch_size_t
            first_frame = latent[:, :, :1, :, :]  # Get first frame [B, C, 1, H, W]
            latent = torch.cat([first_frame.repeat(1, 1, ncopy, 1, 1), latent], dim=2)
            assert latent.shape[2] % patch_size_t == 0

        batch_size, num_channels, num_frames, height, width = latent_1.shape

        # Get prompt embeddings
        _, seq_len, _ = prompt_embedding.shape
        prompt_embedding = prompt_embedding.view(batch_size, seq_len, -1).to(dtype=latent_1.dtype)

        # Add frame dimension to images [B,C,H,W] -> [B,C,F,H,W]
        images_1 = images_1.unsqueeze(2)
        images_2 = images_2.unsqueeze(2)

        # Add noise to images
        image_noise_sigma = torch.normal(
            mean=-3.0, std=0.5, size=(1,), device=self.accelerator.device
        )
        image_noise_sigma = torch.exp(image_noise_sigma).to(dtype=images_1.dtype)
        noisy_images_1 = (
            images_1 + torch.randn_like(images_1) * image_noise_sigma[:, None, None, None, None]
        )
        noisy_images_2 = (
            images_2 + torch.randn_like(images_2) * image_noise_sigma[:, None, None, None, None]
        )

        image_latent_dist_1 = self.components.vae.encode(
            noisy_images_1.to(dtype=self.components.vae.dtype)
        ).latent_dist
        image_latent_dist_2 = self.components.vae.encode(
            noisy_images_2.to(dtype=self.components.vae.dtype)
        ).latent_dist
      
        image_latents_1 = image_latent_dist_1.sample() * self.components.vae.config.scaling_factor
        image_latents_2 = image_latent_dist_2.sample() * self.components.vae.config.scaling_factor
      
        # Sample a random timestep for each sample
        timesteps = torch.randint(
            0,
            self.components.scheduler.config.num_train_timesteps,
            (batch_size,),
            device=self.accelerator.device,
        )
        timesteps = timesteps.long()
        zero_timesteps = torch.zeros(batch_size, dtype=timesteps.dtype, device=timesteps.device)

        # from [B, C, F, H, W] to [B, F, C, H, W]
        latent_1 = latent_1.permute(0, 2, 1, 3, 4)
        latent_2 = latent_2.permute(0, 2, 1, 3, 4)
        image_latents_1 = image_latents_1.permute(0, 2, 1, 3, 4)
        image_latents_2 = image_latents_2.permute(0, 2, 1, 3, 4)

        # Padding image_latents to the same frame number as latent
        padding_shape = (latent_1.shape[0], latent_1.shape[1] - 1, latent_1.shape[2], *latent_1.shape[3:])
        latent_padding = image_latents_1.new_zeros(padding_shape)
        image_latents_1 = torch.cat([image_latents_1, latent_padding], dim=1)
        image_latents_2 = torch.cat([image_latents_2, latent_padding], dim=1)

        # Add noise to latent
        latent_noisy_1 = torch.cat([
            self.components.scheduler.add_noise(latent_1[:, :-1], torch.randn_like(latent_1[:, :-1]), timesteps),
            self.components.scheduler.add_noise(latent_1[:, -1:], torch.randn_like(latent_1[:, -1:]), zero_timesteps)
        ], dim=1)

        latent_noisy_2 = torch.cat([
            self.components.scheduler.add_noise(latent_2[:, :-1], torch.randn_like(latent_2[:, :-1]), timesteps),
            self.components.scheduler.add_noise(latent_2[:, -1:], torch.randn_like(latent_2[:, -1:]), zero_timesteps),
        ], dim=1)

        # Concatenate latent and image_latents in the channel dimension
        latent_img_noisy_1 = torch.cat([latent_noisy_1, image_latents_1], dim=2)
        latent_img_noisy_2 = torch.cat([latent_noisy_2, image_latents_2], dim=2)

        # Prepare rotary embeds
        vae_scale_factor_spatial = 2 ** (len(self.components.vae.config.block_out_channels) - 1)
        transformer_config = self.state.transformer_config
        rotary_emb = (
            self.prepare_rotary_positional_embeddings(
                height=height * vae_scale_factor_spatial,
                width=width * vae_scale_factor_spatial,
                num_frames=num_frames,
                transformer_config=transformer_config,
                vae_scale_factor_spatial=vae_scale_factor_spatial,
                device=self.accelerator.device,
            )
            if transformer_config.use_rotary_positional_embeddings
            else None
        )
        rotary_emb_cv = (
            self.prepare_rotary_positional_embeddings(
                height=height * vae_scale_factor_spatial,
                width=width * vae_scale_factor_spatial,
                num_frames=num_frames*2,
                transformer_config=transformer_config,
                vae_scale_factor_spatial=vae_scale_factor_spatial,
                device=self.accelerator.device,
            )
            if transformer_config.use_rotary_positional_embeddings
            else None
        )
        
        # Predict noise, For CogVideoX1.5 Only.
        ofs_emb = (
            None
            if self.state.transformer_config.ofs_embed_dim is None
            else latent.new_full((1,), fill_value=2.0)
        )
        predicted_noise_1, predicted_noise_2 = self.components.transformer(
            hidden_states_1=latent_img_noisy_1,
            hidden_states_2=latent_img_noisy_2,
            camera_1=camera_1,
            camera_2=camera_2,
            encoder_hidden_states=prompt_embedding,
            timestep=timesteps,
            zero_timestep=zero_timesteps,
            ofs=ofs_emb,
            image_rotary_emb=rotary_emb,
            image_rotary_emb_cv=rotary_emb_cv,
            return_dict=False,
        )
        
        # Denoise
        latent_pred_1 = self.components.scheduler.get_velocity(
            predicted_noise_1, latent_noisy_1, timesteps
        )

        latent_pred_2 = self.components.scheduler.get_velocity(
            predicted_noise_2, latent_noisy_2, timesteps
        )

        alphas_cumprod = self.components.scheduler.alphas_cumprod[timesteps]
        weights = 1 / (1 - alphas_cumprod)
        while len(weights.shape) < len(latent_pred_1.shape):
            weights = weights.unsqueeze(-1)
        
        loss1 = torch.mean((weights * (latent_pred_1[:, :-1] - latent_1[:, :-1]) ** 2).reshape(batch_size, -1), dim=1)
        loss2 = torch.mean((weights * (latent_pred_2[:, :-1] - latent_2[:, :-1]) ** 2).reshape(batch_size, -1), dim=1)
        loss = (loss1 + loss2).mean()

        return loss

    @override
    def validation_step(
        self, eval_data: Dict[str, Any], pipe: CogVideoXImageToVideoPipeline
    ) -> List[Tuple[str, Image.Image | List[Image.Image]]]:
        """
        Return the data that needs to be saved. For videos, the data format is List[PIL],
        and for images, the data format is PIL
        """
        prompt, image, video = eval_data["prompt"], eval_data["image"], eval_data["video"]

        video_generate = pipe(
            num_frames=self.state.train_frames,
            height=self.state.train_height,
            width=self.state.train_width,
            prompt=prompt,
            image=image,
            generator=self.state.generator,
        ).frames[0]
        return [("video", video_generate)]

    def prepare_rotary_positional_embeddings(
        self,
        height: int,
        width: int,
        num_frames: int,
        transformer_config: Dict,
        vae_scale_factor_spatial: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        grid_height = height // (vae_scale_factor_spatial * transformer_config.patch_size)
        grid_width = width // (vae_scale_factor_spatial * transformer_config.patch_size)

        if transformer_config.patch_size_t is None:
            base_num_frames = num_frames
        else:
            base_num_frames = (
                num_frames + transformer_config.patch_size_t - 1
            ) // transformer_config.patch_size_t

        freqs_cos, freqs_sin = get_3d_rotary_pos_embed(
            embed_dim=transformer_config.attention_head_dim,
            crops_coords=None,
            grid_size=(grid_height, grid_width),
            temporal_size=base_num_frames,
            grid_type="slice",
            max_size=(grid_height, grid_width),
            device=device,
        )

        return freqs_cos, freqs_sin


register("cogvideox-i2v", "lora", CogVideoXI2VLoraTrainer)
