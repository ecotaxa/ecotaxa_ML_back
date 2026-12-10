#
# Data generator for EcoTaxa images
#
# (c) 2021 Thelma Panaiotis, Jean-Olivier Irisson, GNU General Public License v3

#
# TODO: Implement crop for scale bar from https://github.com/ThelmaPana/plankton_classif_benchmark/blob/main/datasets.py
#

# import lycon  # image loading, manipulation
import os

import cv2 as cv
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer  # one-hot encoder

from helpers.DynamicLogs import get_logger
from .augmenters import augmenter

logger = get_logger(__name__)


class ImageReadError(RuntimeError):
    """Raised when an image cannot be read and the generator is in strict mode."""


class EcoTaxaGenerator(object):
    """
    Generates data batches

    Args:
        images_paths (list/ndarray, str): paths to images
        input_shape (tuple, int): dimensions of the input images for the network
        labels (list/ndarray, str): image labels (as text) or None for an unlabelled batch
        classes (list, str): all classes to consider for the classification,
            or None for an unlabelled batch
        batch_size (int): number of images in a batch
            larger means faster/better training/evaluation but higher GPU memory use
        shuffle (bool) : whether to shuffle inputs between epochs
            usually True for training, False otherwise
        augment (bool) : whether to use data augmentation on the input
            usually True for training, False otherwise
        upscale (bool) : whether to scale small images up to the input shape
            if False, small images are just padded
        crop (tuple, int) : number of pixels to crop from the top,right,bottom,left.
        on_error (str) : what to do when an image cannot be read:
            "raise" to fail fast, "skip" to log the error and omit the image.
            Skipped images are removed from both the batch and its labels, so
            the two always stay aligned.

    Returns:
        A batch of `batch_size` images (4D ndarray) and one-hot encoded labels (2D ndarray)

    """

    def __init__(
        self,
        images_paths,
        input_shape,
        labels=None,
        classes=None,
        batch_size=32,
        shuffle=False,
        augment=False,
        upscale=True,
        crop=(0, 0, 0, 0),
        on_error="skip",
    ):
        """Initialization of settings"""
        if on_error not in ("skip", "raise"):
            raise ValueError("on_error must be 'skip' or 'raise', got %r" % on_error)
        # initialize constants
        self.images_paths = images_paths
        self.labels = labels
        self.input_shape = input_shape
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment
        self.upscale = upscale
        self.crop = crop
        self.on_error = on_error

        if labels is not None:
            # Initialize the one-hot encoder
            mlb = MultiLabelBinarizer(classes=classes)
            self.class_encoder = mlb

        # print('Nb of images : ' + str(len(self.images_paths)))
        # print('Nb of labels : ' + str(len(self.labels)))
        # print('Input shape : ' + str(self.input_shape))
        # print('Batch size : ' + str(self.batch_size))
        # print('Shuffle inputs : ' + str(self.shuffle))
        # print('Augment inputs : ' + str(self.augment))
        # print('Upscale small images : ' + str(self.upscale))

        self.on_epoch_end()

    def __len__(self):
        """Compute the number of batches to cover the dataset in one epoch"""
        return int(np.ceil(len(self.images_paths) / self.batch_size))
        # NB: use np.ceil instead of np.floor to be sure to see all items
        #     (important for the test set in particular)

    def on_epoch_end(self):
        """Update indexes after each epoch"""
        # reinitialise indexes
        self.indexes = np.arange(len(self.images_paths))
        # and, if chosen, shuffle them between epochs, to make sure the batches
        # are not always the same
        if self.shuffle:
            np.random.shuffle(self.indexes)

    @staticmethod
    def padding_value(img):
        """Compute value to use to pad an image, as the median value of border pixels"""
        # get height and width of image
        h, w = img.shape[0:2]

        # concatenate border pixels in an array
        borders = np.concatenate(
            (
                img[:, 0],  # left column
                img[:, w - 1],  # right column
                img[0, 1 : w - 2],  # top line without corners
                img[h - 1, 1 : w - 2],  # bottom line without corners
            ),
            axis=0,
        )

        # compute the median
        pad_value = np.median(borders)

        return pad_value

    @staticmethod
    def dbg_save(img, path):
        for_save = 255 * (img - img.min()) / (img.max() - img.min())
        for_save = np.array(for_save, np.int32)
        cv.imwrite(path, for_save)

    def _read_image(self, path):
        """Read one image, applying the configured error policy."""
        red = cv.imread(path)
        if red is None:
            if not os.path.exists(path):
                msg = "IMAGE NOT FOUND: %s"
            else:
                msg = "IMAGE COULD NOT BE READ: %s"
            logger.error(msg, path)
            if self.on_error == "raise":
                raise ImageReadError(msg % path)
            return None
        # TODO: No idea why the 255
        return red.astype(np.float32) / np.float32(255.0)

    def get_batch_with_indexes(self, index):
        """
        Generate one batch and return the indexes of the source items it contains.

        When some images are skipped, the labels are selected using the same
        indexes, so images and labels never get out of sync.

        :return: (images, encoded_labels, valid_indexes)
        """
        # pick indexes of images for this batch
        indexes = self.indexes[index * self.batch_size : (index + 1) * self.batch_size]

        # select and load images from this batch
        batch_paths = [self.images_paths[i] for i in indexes]
        loaded = []
        for src_index, p in zip(indexes, batch_paths):
            img = self._read_image(p)
            if img is not None:
                loaded.append((int(src_index), p, img))

        valid_indexes = [src_index for src_index, _, _ in loaded]

        # resize images to the input dimension of the network
        batch_prepared_images = []
        input_size = self.input_shape[0]  # NB: assumes square input
        for _src_index, its_path, img in loaded:
            # self.dbg_save(img, "/tmp/out_raw.jpg")
            # crop a defined number of pixels from the sides
            t, r, b, l = self.crop
            h, w = img.shape[0:2]
            new_h = h - b
            new_w = w - r
            if new_h <= 0 or new_w <= 0:
                logger.warning("Crop would make impossible image for %s", its_path)
            else:
                img = img[t:new_h, l:new_w, :]
            # TODO crop to object, automatically

            h, w = img.shape[0:2]

            # compute largest dimension (hor or ver)
            dim_max = max(h, w)

            # upscale small images or downscale large ones
            if self.upscale or (dim_max > input_size):
                # resize image so that largest dim is now equal to input_size
                # img = lycon.resize(
                #     img,
                #     height=max(h * input_size // dim_max, 1),
                #     width=max(w * input_size // dim_max, 1),
                #     interpolation=lycon.Interpolation.AREA
                # )
                new_height = max(h * input_size // dim_max, 1)
                new_width = max(w * input_size // dim_max, 1)
                img = cv.resize(
                    img, (new_width, new_height), interpolation=cv.INTER_AREA
                )
                h, w = img.shape[0:2]

            # TODO review the following for speed, possibly

            # create a square, empty output, of desired dimension, filled with padding value
            pad_value = self.padding_value(img)
            img_square = np.full(self.input_shape, pad_value, dtype=np.float32)

            # compute number of pixels to leave blank
            offset_ver = int((input_size - h) / 2)  # on top and bottom of image
            offset_hor = int((input_size - w) / 2)  # on left and right of image

            # replace pixels by input image
            img_square[offset_ver : offset_ver + h, offset_hor : offset_hor + w] = img
            batch_prepared_images.append(img_square)

            # self.dbg_save(img_square, "/tmp/out_rsz.jpg")

        # convert to array of _float32_ images, for efficiency
        if batch_prepared_images:
            batch_prepared_images = np.array(batch_prepared_images, dtype="float32")
            # augment images
            if self.augment:
                batch_prepared_images = augmenter(batch_prepared_images)
        else:
            # Keep a valid (empty) batch shape for callers such as keras.Sequence
            batch_prepared_images = np.empty(
                (0,) + tuple(self.input_shape), dtype="float32"
            )

        # extract the labels corresponding to the loaded indexes, when they are provided
        if self.labels is not None:
            batch_labels = [self.labels[i] for i in valid_indexes]
            if batch_labels:
                encoded = [[label] for label in batch_labels]
                batch_encoded_labels = self.class_encoder.fit_transform(encoded)
            else:
                nb_classes = (
                    len(self.class_encoder.classes)
                    if self.class_encoder.classes is not None
                    else 0
                )
                batch_encoded_labels = np.empty((0, nb_classes), dtype="int64")
        else:
            batch_encoded_labels = None

        # return reshaped images, labels and which source items are in the batch
        return batch_prepared_images, batch_encoded_labels, valid_indexes

    def __getitem__(self, index):
        """Generate one batch of data, in the format expected by Keras."""
        batch_prepared_images, batch_encoded_labels, _ = self.get_batch_with_indexes(
            index
        )
        return batch_prepared_images, batch_encoded_labels
