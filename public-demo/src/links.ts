export interface ProjectLinks {
  readonly authorName: string;
  readonly authorUrl: string;
  readonly paper: string | null;
  readonly code: string;
  readonly weights: string | null;
}

export const PROJECT_LINKS: ProjectLinks = {
  authorName: "Akrit Woranithiphong",
  authorUrl: "https://akritw.com",
  paper: "https://arxiv.org/abs/2612.45989",
  code: "https://github.com/AkritW/tiny-chess-networks",
  weights: "https://huggingface.co/akritw/tiny-chess-networks",
};
