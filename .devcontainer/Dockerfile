FROM althack/ros2:humble-dev

# Recording only: rosbag2 with the mcap storage, and topic_tools to throttle the depth images.
# The images come from the RealSense node in the Navigation container.
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
   && apt-get install -y --no-install-recommends \
      ros-humble-rmw-cyclonedds-cpp \
      ros-humble-rosbag2-storage-mcap \
      ros-humble-topic-tools \
   && apt-get autoremove -y \
   && apt-get clean -y \
   && rm -rf /var/lib/apt/lists/*
ENV DEBIAN_FRONTEND=dialog

# Set up auto-source of workspace for ros user
ARG WORKSPACE
RUN echo "if [ -f ${WORKSPACE}/install/setup.bash ]; then source ${WORKSPACE}/install/setup.bash; fi" >> /home/ros/.bashrc
