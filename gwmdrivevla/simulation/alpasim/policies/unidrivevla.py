# Modified for GWMDriveVLA: package integration and release scope.
"""Frozen UniDriveVLA Stage-2 inputs with real camera geometry and past poses."""
from __future__ import annotations
import numpy as np
from .common import (NATIVE_TO_RIG, prepare_unidrive_image, native_history_offsets,
                     route_in_pose, decoded_plan, collated, base_sample)


class UniDriveVLAPolicy:
    def __init__(self, model, processor, manifest, sha):
        self.model, self.processor, self.manifest, self.sha = model,processor,manifest,sha
        aug = model.native_transform.data_aug_conf
        self.image_size = (int(aug['H']),int(aug['W']))
        self.previous_token = ''

    def reset(self):
        self.model.reset_closed_loop()
        self.previous_token = ''

    def canonical(self, observation):
        sample = base_sample(observation)
        sensors = sample['sensors']
        names = self.manifest['requirements']['camera_order']
        images, projections, sizes, calibration = {},{},{},{}
        for name in names:
            image, projection, c = prepare_unidrive_image(observation.cameras[name][-1],
                                                       observation.calibration[name],self.image_size)
            images[name] = image; projections[name] = projection; sizes[name] = c.image_size
            calibration[name] = {'intrinsic':c.intrinsics}
        sensors.update(images=images,projection=projections,image_size=sizes,calibration=calibration,
                       camera_order=list(names),lidar={'lidar_to_ego':NATIVE_TO_RIG.copy()})
        sample['ego'].update(pose=observation.anchor_to_local.copy(),
                             history=native_history_offsets(observation.ego_poses_to_local))
        # Navigation uses only the simulator's current legal map route.
        route = route_in_pose(observation,observation.anchor_to_local)
        point = route[-1]
        bearing = np.arctan2(point[1],point[0])
        command = np.zeros(3,np.float32)
        command[0 if bearing < -.35 else 1 if bearing > .35 else 2] = 1
        sample['navigation'].update(command=command,route=route,target_point=point)
        sample['meta']['prev_token'] = self.previous_token
        return sample

    def predict(self, observation):
        from gwmdrivevla.engine.batch import move_to_device
        canonical = collated(self.canonical(observation))
        prepared=(self.processor.prepare_online(canonical)
                  if self.manifest['checkpoint_role']=='released_stage3_overlay'
                  else self.processor.prepare(canonical,training=False))
        native = move_to_device(prepared,'cuda:0')
        prediction = self.model.infer_closed_loop(native,canonical)
        plan = decoded_plan(prediction,self.sha,6,.5)
        self.previous_token = observation.session_id+':'+str(observation.time_now_us)
        return plan
