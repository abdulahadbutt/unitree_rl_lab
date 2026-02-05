#pragma once

#include "FSM/State_RLBase.h"
#include <deque>
#include <vector>
#include <Eigen/Dense>

class State_MaskedMimic : public FSMState
{
public:
    State_MaskedMimic(int state_mode, std::string state_string);

    void enter();

    void run();
    
    void policy_loop();

    void updateHistory();
    
    void exit()
    {
        policy_thread_running = false;
        if (policy_thread.joinable()) {
            policy_thread.join();
        }
    }

    class MotionLoader_;

    static std::shared_ptr<MotionLoader_> motion; // for obs computation

    static std::deque<std::vector<float>> history_dof_pos_;
    static std::deque<std::vector<float>> history_dof_vel_;
    static std::deque<std::vector<float>> history_root_quat_;
    static std::deque<std::vector<float>> history_root_ang_vel_;
    static std::deque<std::vector<float>> history_anchor_rot_;

    static const int history_length;

private:
    std::unique_ptr<isaaclab::ManagerBasedRLEnv> env;
    std::shared_ptr<MotionLoader_> motion_; // for saving

    std::thread policy_thread;
    bool policy_thread_running = false;
    std::array<float, 2> time_range_;
};

class State_MaskedMimic::MotionLoader_
{
public:
    MotionLoader_(std::string motion_file, float fps)
    : dt(1.0f / fps)
    {
        auto data = isaaclab::load_csv(motion_file);
        
        num_frames = data.size();
        duration = num_frames * dt;
        
        // CSV Format assumption:
        // 0-2: root_pos (3)
        // 3-6: root_quat (4)
        // 7-35: dof_pos (29)
        // 36-64: dof_vel (29)
        // 65-X: body_pos (num_bodies * 3)
        // X-Y: body_rot (num_bodies * 4)
        
        // G1 has 29 DOFs.
        int num_dofs = 29;
        // Typical G1 body count ~30? We need to know exact count or parse from file width.
        // For G1_29dof, check urdf or existing code. standard G1 usually has ~30 links.
        // Let's rely on the export script to organize this consistently.
                
        for(int i(0); i < num_frames; ++i)
        {
            // Root
            root_positions.push_back(Eigen::VectorXf::Map(data[i].data(), 3));
            root_quaternions.push_back(Eigen::Quaternionf(data[i][6], data[i][3], data[i][4], data[i][5])); // w, x, y, z
            
            // DOF
            int offset = 7;
            dof_positions.push_back(Eigen::VectorXf::Map(data[i].data() + offset, num_dofs));
            offset += num_dofs;
            
            dof_velocities.push_back(Eigen::VectorXf::Map(data[i].data() + offset, num_dofs));
            offset += num_dofs;
            
            // Body Pos
            int remain = data[i].size() - offset;
            // flattened: body_pos(3) + body_rot(4) + body_vel(3) + body_ang_vel(3) = 13 floats per body
            int nums_per_body = 13;
            int num_bodies = remain / nums_per_body; 
            
            body_positions.push_back(Eigen::VectorXf::Map(data[i].data() + offset, num_bodies * 3));
            offset += num_bodies * 3;
            
            body_rotations.push_back(Eigen::VectorXf::Map(data[i].data() + offset, num_bodies * 4));
            offset += num_bodies * 4;

            body_velocities.push_back(Eigen::VectorXf::Map(data[i].data() + offset, num_bodies * 3));
            offset += num_bodies * 3;

            body_angular_velocities.push_back(Eigen::VectorXf::Map(data[i].data() + offset, num_bodies * 3));
            offset += num_bodies * 3;
        }

        update(0.0f);
    }

    void update(float time) 
    {
        float phase = std::clamp(time / duration, 0.0f, 1.0f);
        index_0_ = std::round(phase * (num_frames - 1));
        index_1_ = std::min(index_0_ + 1, num_frames - 1);
        blend_ = std::round((time - index_0_ * dt) / dt * 1e5f) / 1e5f;
    }

    void reset(const isaaclab::ArticulationData & data, float t = 0.0f)
    {
        update(t);
        auto init_to_anchor = isaaclab::yawQuaternion(this->root_quaternion()).toRotationMatrix();
        auto world_to_anchor = isaaclab::yawQuaternion(data.root_quat_w).toRotationMatrix();
        world_to_init_ = world_to_anchor * init_to_anchor.transpose();
    }

    Eigen::VectorXf joint_pos() {
        return dof_positions[index_0_] * (1 - blend_) + dof_positions[index_1_] * blend_;
    }

    Eigen::VectorXf root_position() {
        return root_positions[index_0_] * (1 - blend_) + root_positions[index_1_] * blend_;
    }

    Eigen::VectorXf joint_vel() {
        return dof_velocities[index_0_] * (1 - blend_) + dof_velocities[index_1_] * blend_;
    }

    Eigen::Quaternionf root_quaternion() {
        return root_quaternions[index_0_].slerp(blend_, root_quaternions[index_1_]);
    }
    
    Eigen::VectorXf body_pos() {
        return body_positions[index_0_] * (1 - blend_) + body_positions[index_1_] * blend_;
    }
    
    Eigen::VectorXf body_rot() {
        return body_rotations[index_0_] * (1 - blend_) + body_rotations[index_1_] * blend_;
    }

    Eigen::VectorXf body_vel() {
        return body_velocities[index_0_] * (1 - blend_) + body_velocities[index_1_] * blend_;
    }

    Eigen::VectorXf body_ang_vel() {
        return body_angular_velocities[index_0_] * (1 - blend_) + body_angular_velocities[index_1_] * blend_;
    }

    float dt;
    int num_frames;
    float duration;

    std::vector<Eigen::VectorXf> root_positions;
    std::vector<Eigen::Quaternionf> root_quaternions;
    std::vector<Eigen::VectorXf> dof_positions;
    std::vector<Eigen::VectorXf> dof_velocities;
    std::vector<Eigen::VectorXf> body_positions; 
    std::vector<Eigen::VectorXf> body_rotations;
    std::vector<Eigen::VectorXf> body_velocities;
    std::vector<Eigen::VectorXf> body_angular_velocities;

    Eigen::Matrix3f world_to_init_;
private:
    int index_0_;
    int index_1_;
    float blend_;
};

REGISTER_FSM(State_MaskedMimic)
