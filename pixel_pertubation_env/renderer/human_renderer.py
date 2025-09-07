import pygame
import numpy as np
import os

from .labels import cifar10_labels


class Colors:
    Black = (0, 0, 0, 255)
    GrayTranslauscent = (30, 30, 30, 32)
    White = (255, 255, 255, 255)
    Red = (255, 0, 120, 180)


class Simulator:
    def __init__(self, dims=(32, 32, 3), fps=30):
        pygame.init()
        pygame.font.init()
        pygame.display.set_caption("Human renderer")
        font_path = os.path.join(os.path.dirname(__file__),
                                 'Rubik-Medium.ttf')

        self.w, self.h = 500, 500
        self.dims = dims
        self.font = pygame.font.Font(font_path, 24)
        self.font_small = pygame.font.Font(font_path, 18)
        self.win = pygame.display.set_mode((self.w, self.h))
        self.timer = pygame.time.Clock()
        self.fps = fps

    def draw_grid(self, image: np.ndarray):
        pixel_size = 10
        w, h, d = self.dims
        grid = pygame.Surface((pixel_size*w, pixel_size*h), pygame.SRCALPHA)
        for x in range(w):
            for y in range(h):
                pixel_rect = pygame.Surface((pixel_size, pixel_size))
                pixel_rect.fill(image[y, x])
                grid.blit(pixel_rect, (pixel_size*x, pixel_size*y))
        grid_pos = (self.w//2 - grid.get_width()//2,
                    40 + (self.h-40)//2 - grid.get_height()//2)
        self.win.blit(grid, grid_pos)

    def create_frame(self, image: np.ndarray, prediction=0, certainty=0.9, iteration=1,
                     source_pred=0, source_certainty=0.9):
        title_color = Colors.Black if prediction == source_pred else Colors.Red

        self.win.fill(Colors.White)

        top_bar = pygame.Surface((self.w, 40), pygame.SRCALPHA)
        top_bar.fill(Colors.GrayTranslauscent)

        fps = self.font_small.render(f"FPS: {self.timer.get_fps():.0f}", True,
                                     Colors.Black)
        fps_pos = (20,
                   top_bar.get_height()//2 - fps.get_height()//2)
        top_bar.blit(fps, fps_pos)

        prediction = self.font.render(
            f"{cifar10_labels[prediction]} ({100*certainty:.1f}%)", True, title_color)

        prediction_pos = (top_bar.get_width()//2 - prediction.get_width()//2,
                          top_bar.get_height()//2 - prediction.get_height()//2)
        top_bar.blit(prediction, prediction_pos)

        iteration_label = self.font_small.render(f"{iteration}#", True,
                                                 Colors.Black)
        iteration_label_pos = (self.w - iteration_label.get_width() - 20,
                               top_bar.get_height()//2 - iteration_label.get_height()//2)

        self.win.blit(iteration_label, iteration_label_pos)
        self.draw_grid(image)

        self.win.blit(top_bar, (0, 0))

    def render(self, image: np.ndarray, prediction=0, certainty=0.9, iteration=1,
               source_pred=0, source_certainty=0.9):
        self.timer.tick(self.fps)

        self.create_frame(image, prediction, certainty,
                          iteration, source_pred, source_certainty)
        pygame.display.update()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
