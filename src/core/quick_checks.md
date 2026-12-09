1. make sure the file paths are either using the os library or the Pathlib library
2. Make sure that you are correctly using get_path() and get_config() methods from the configs class into your other modules while creating objects and resolving
3. verify configs are correctly mentioned in the configs.yaml file and correctly loaded in each file
4. verify each file has proper logging
5. ensure correct paths are being used in each module
5. lint all files for bugs
7. ensure solid design principles
8. in the calieration pipeline classs inside run method, we check for if video doesnt have homography adn then get points and then if it doesnt have camera pos, we again ask users to click on points. this is redundant and frustrating. fix this (camera_matrice.py)
9. keep in mind that default start frame in case no segments are available before homography/camera_pos calculation is 7500 - according to BWF videos. actual videos from real users may be short and we might kip through the entire video or most of 
10. Verify test_physics.py and test_verify_coords.py to ensure mock data is of good quality and all cases are being covered.
11. verify all configs and paths used in the refactor are also present in configs.yaml
12. can implement a path builder method to build paths to desired destinations (such as source or save dirs) so that i dont need to rewrite path before running commands again and again
13. verify better error handling and better test coverage (improve on the unit tests and add functional, component and integration tests) across the project
14. break down functions even further wherever possible.
15. Can drop --large flag for tracknet entirely. it gives no meaningful addition to the results. Also, we can reaplace the weights mode with non overlap mode. thus we can improve the efficiency by 4x compared to --large weights mode. The next point is that non overlap mode performs worse during the start and the end of the rally, so to use this, we will need to consider how to drop the frames. Help can be taken from hte drop_frames.json file in corrected_test_label inside the TracknetV3 dir. To deal with potential variance in data - use a kalman filter probably
