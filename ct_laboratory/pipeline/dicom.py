"""Minimal CT Image Storage export of a HU volume [X, Y, Z] (one file per slice)."""
import os, datetime
import numpy as np


def write_series(volume_hu, spacing_mm, folder, patient_id, series_description, study_uid=None):
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import generate_uid, ExplicitVRLittleEndian
    os.makedirs(folder, exist_ok=True); v = np.clip(np.round(np.asarray(volume_hu)), -1024, 32767).astype(np.int16); nx, ny, nz = v.shape
    study_uid = study_uid or generate_uid(entropy_srcs=[patient_id]); series_uid = generate_uid(); now = datetime.datetime.now()
    for k in range(nz):
        meta = FileMetaDataset(); meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"; meta.MediaStorageSOPInstanceUID = generate_uid(); meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = meta.MediaStorageSOPClassUID; ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID; ds.Modality = "CT"; ds.ImageType = ["DERIVED", "SECONDARY", "AXIAL"]
        ds.PatientName = patient_id; ds.PatientID = patient_id; ds.StudyInstanceUID = study_uid; ds.SeriesInstanceUID = series_uid; ds.FrameOfReferenceUID = study_uid + ".1"
        ds.StudyDate = ds.SeriesDate = ds.ContentDate = now.strftime("%Y%m%d"); ds.StudyTime = ds.SeriesTime = ds.ContentTime = now.strftime("%H%M%S")
        ds.StudyDescription = "Static CT virtual clinical trial (simulation)"; ds.SeriesDescription = series_description; ds.Manufacturer = "ct_laboratory"; ds.SeriesNumber = 1; ds.InstanceNumber = k + 1
        ds.Rows, ds.Columns = ny, nx; ds.PixelSpacing = [float(spacing_mm[1]), float(spacing_mm[0])]; ds.SliceThickness = float(spacing_mm[2])
        ds.ImagePositionPatient = [-(nx - 1) / 2 * spacing_mm[0], -(ny - 1) / 2 * spacing_mm[1], k * float(spacing_mm[2])]; ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]; ds.SliceLocation = k * float(spacing_mm[2])
        ds.SamplesPerPixel = 1; ds.PhotometricInterpretation = "MONOCHROME2"; ds.BitsAllocated = 16; ds.BitsStored = 16; ds.HighBit = 15; ds.PixelRepresentation = 1
        ds.RescaleIntercept = 0; ds.RescaleSlope = 1; ds.RescaleType = "HU"; ds.WindowCenter = -600; ds.WindowWidth = 1500
        ds.PixelData = np.ascontiguousarray(v[:, :, k].T).tobytes()
        ds.save_as(os.path.join(folder, f"{k + 1:04d}.dcm"), enforce_file_format=True)
