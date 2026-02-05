#include "State_MaskedMimic.h"
#include "unitree_articulation.h"
#include <random>

std::shared_ptr<State_MaskedMimic::MotionLoader_> State_MaskedMimic::motion;
std::deque<std::vector<float>> State_MaskedMimic::history_dof_pos_;
std::deque<std::vector<float>> State_MaskedMimic::history_dof_vel_;
std::deque<std::vector<float>> State_MaskedMimic::history_root_quat_;
std::deque<std::vector<float>> State_MaskedMimic::history_root_ang_vel_;
std::deque<std::vector<float>> State_MaskedMimic::history_anchor_rot_;
const int State_MaskedMimic::history_length = 3;

State_MaskedMimic::State_MaskedMimic(int state_mode, std::string state_string) : FSMState(state_mode, state_string)
{
    motion = std::make_shared<MotionLoader_>(
        "/home/ahadbutt/Projects/Thesis/unitree_rl_lab/deploy/robots/g1_29dof/config/motion/masked_mimic/motion.csv",
        50.0f
    );
}

void State_MaskedMimic::enter()
{
    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(
        YAML::LoadFile("/home/ahadbutt/Projects/Thesis/unitree_rl_lab/deploy/robots/g1_29dof/config/policy/masked_mimic/params/deploy.yaml"),
        std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate)
    );
    env->alg = std::make_unique<isaaclab::OrtRunner>("/home/ahadbutt/Projects/Thesis/unitree_rl_lab/deploy/robots/g1_29dof/config/policy/masked_mimic/masked_mimic.onnx");

    time_range_[0] = 0.0f;
    time_range_[1] = motion->duration;
    motion->update(0.0f);
    
    // Set gains
    for (int i = 0; i < env->robot->data.joint_stiffness.size(); ++i)
    {
        lowcmd->msg_.motor_cmd()[i].kp() = env->robot->data.joint_stiffness[i];
        lowcmd->msg_.motor_cmd()[i].kd() = env->robot->data.joint_damping[i];
        lowcmd->msg_.motor_cmd()[i].dq() = 0;
        lowcmd->msg_.motor_cmd()[i].tau() = 0;
    }

    env->reset();

    // Start policy thread
    policy_thread_running = true;
    policy_thread = std::thread(&State_MaskedMimic::policy_loop, this);
}

// This function polls actions from the environment and sends them to the robot
void State_MaskedMimic::run()
{
    if (!env || !env->action_manager) return;
    
    // Check if actions are available
    auto action = env->action_manager->processed_actions();
    if (action.size() == 0) return;

    for(int i(0); i < env->robot->data.joint_ids_map.size(); i++) {
        // Map action to motor command. Assuming action is target joint position.
        // Check deploy.yaml action config to be sure. 
        // MaskedMimic usually outputs target joint positions.
        lowcmd->msg_.motor_cmd()[env->robot->data.joint_ids_map[i]].q() = action[i];
   
        // Set gains from robot config if needed (done in enter usually)
    }
}

// Thread function
void State_MaskedMimic::policy_loop()
{
    using clock = std::chrono::high_resolution_clock;
    const std::chrono::duration<double> desiredDuration(env->step_dt);
    const auto dt = std::chrono::duration_cast<clock::duration>(desiredDuration);

    auto sleepTill = clock::now() + dt;

    long long iter_ = 0;
    while (policy_thread_running) {
        
        // Update robot data from lowstate
        env->robot->update(); // Critical: updates q, dq, etc. from lowstate
        
        // Update motion time
        float current_time = iter_ * env->step_dt;
        if (current_time > motion->duration) {
            iter_ = 0;
            current_time = 0;
        }
        motion->update(current_time);
        
        updateHistory();
        
        env->step();
        
        iter_++;
        
        std::this_thread::sleep_until(sleepTill);
        sleepTill += dt;
    }
}

void State_MaskedMimic::updateHistory()
{
    if (!env || !env->robot) return;
    auto & asset = env->robot;
    
    // Get current states
    // Joint Pos
    std::vector<float> j_pos;
    if(asset->data.joint_ids_map.empty()) {
        j_pos.resize(asset->data.joint_pos.size());
        for(size_t i=0; i<asset->data.joint_pos.size(); i++) j_pos[i] = asset->data.joint_pos[i];
    } else {
        j_pos.resize(asset->data.joint_ids_map.size());
        for(size_t i=0; i<asset->data.joint_ids_map.size(); i++) j_pos[i] = asset->data.joint_pos[asset->data.joint_ids_map[i]];
    }

    // Joint Vel
    std::vector<float> j_vel;
    if(asset->data.joint_ids_map.empty()) {
        j_vel.resize(asset->data.joint_vel.size());
        for(size_t i=0; i<asset->data.joint_vel.size(); i++) j_vel[i] = asset->data.joint_vel[i];
    } else {
        j_vel.resize(asset->data.joint_ids_map.size());
        for(size_t i=0; i<asset->data.joint_ids_map.size(); i++) j_vel[i] = asset->data.joint_vel[asset->data.joint_ids_map[i]];
    }

    // Root Quat (x, y, z, w)
    std::vector<float> r_quat = {asset->data.root_quat_w.x(), asset->data.root_quat_w.y(), asset->data.root_quat_w.z(), asset->data.root_quat_w.w()};
    
    // Root Ang Vel
    std::vector<float> r_ang_vel = {asset->data.root_ang_vel_b.x(), asset->data.root_ang_vel_b.y(), asset->data.root_ang_vel_b.z()};

    // Anchor Rot (same as root for now)
    std::vector<float> a_rot = r_quat;

    // Push back
    history_dof_pos_.push_back(j_pos);
    if(history_dof_pos_.size() > history_length) history_dof_pos_.pop_front();
    
    history_dof_vel_.push_back(j_vel);
    if(history_dof_vel_.size() > history_length) history_dof_vel_.pop_front();
    
    history_root_quat_.push_back(r_quat);
    if(history_root_quat_.size() > history_length) history_root_quat_.pop_front();

    history_root_ang_vel_.push_back(r_ang_vel);
    if(history_root_ang_vel_.size() > history_length) history_root_ang_vel_.pop_front();

    history_anchor_rot_.push_back(a_rot);
    if(history_anchor_rot_.size() > history_length) history_anchor_rot_.pop_front();
    
    // If history is not full (start of episode), fill with current
    while(history_dof_pos_.size() < history_length) history_dof_pos_.push_front(j_pos);
    while(history_dof_vel_.size() < history_length) history_dof_vel_.push_front(j_vel);
    while(history_root_quat_.size() < history_length) history_root_quat_.push_front(r_quat);
    while(history_root_ang_vel_.size() < history_length) history_root_ang_vel_.push_front(r_ang_vel);
    while(history_anchor_rot_.size() < history_length) history_anchor_rot_.push_front(a_rot);
}

// ----------------------
// Observation Registrations
// ----------------------

namespace isaaclab {
namespace mdp {

REGISTER_OBSERVATION(masked_mimic_ref_pos)
{
    auto body_pos = State_MaskedMimic::motion->body_pos();
    return std::vector<float>(body_pos.data(), body_pos.data() + body_pos.size());
}

REGISTER_OBSERVATION(masked_mimic_ref_rot)
{
    auto body_rot = State_MaskedMimic::motion->body_rot();
    return std::vector<float>(body_rot.data(), body_rot.data() + body_rot.size());
}

REGISTER_OBSERVATION(masked_mimic_body_masks)
{
    // Return all 1s for now, implying full body tracking
    // Size depends on body count. Assuming G1 has roughly 30 bodies?
    // We should probably get this from the robot config or motion file dimensionality.
    // For now, let's infer from motion data size if possible, or hardcode based on safe assumptions.
    // Motion loader knows the size.
    
    int num_bodies = State_MaskedMimic::motion->body_positions[0].size() / 3;
    return std::vector<float>(num_bodies, 1.0f); 
}

REGISTER_OBSERVATION(vae_noise)
{
    // Generate random noise [1, 32] or whatever latent dim is.
    // Assuming latent dim 32 for now, or read from config if possible.
    int latent_dim = 32; 
    std::vector<float> noise(latent_dim);
    static std::default_random_engine generator;
    static std::normal_distribution<float> distribution(0.0, 1.0);
    
    for (int i=0; i<latent_dim; ++i) {
        noise[i] = distribution(generator);
    }
    return noise;
}

REGISTER_OBSERVATION(root_body_rot)
{
    auto & asset = env->robot;
    // root_quat_w is w, x, y, z
    auto data = asset->data.root_quat_w;
    return std::vector<float>{data.x(), data.y(), data.z(), data.w()}; 
}

REGISTER_OBSERVATION(anchor_body_rot)
{
    // Anchor rotation (usually pelvis/root projected to heading)
    // For MaskedMimic, sometimes it wants the raw root rotation or a stabilized one.
    // In `export_utils.py`, `anchor_body_rot` maps to `anchor_body_rot`.
    // Let's return the root rotation for now as 'anchor' is often root.
    auto & asset = env->robot;
    auto data = asset->data.root_quat_w;
    return std::vector<float>{data.x(), data.y(), data.z(), data.w()};
}

REGISTER_OBSERVATION(reference_motion_joint_pos)
{
     auto data = State_MaskedMimic::motion->joint_pos();
     return std::vector<float>(data.data(), data.data() + data.size());
}

REGISTER_OBSERVATION(reference_motion_joint_vel)
{
     auto data = State_MaskedMimic::motion->joint_vel();
     return std::vector<float>(data.data(), data.data() + data.size());
}

REGISTER_OBSERVATION(reference_motion_body_rot)
{
     auto data = State_MaskedMimic::motion->body_rot();
     return std::vector<float>(data.data(), data.data() + data.size());
}

REGISTER_OBSERVATION(reference_motion_body_ang_vel)
{
     auto data = State_MaskedMimic::motion->body_ang_vel();
     return std::vector<float>(data.data(), data.data() + data.size());
}

REGISTER_OBSERVATION(masked_mimic_body_pos_approx)
{
    // Approximation: use reference motion body positions 
    // This assumes perfect tracking of the reference motion for the body positions input.
    auto body_pos = State_MaskedMimic::motion->body_pos();
    return std::vector<float>(body_pos.data(), body_pos.data() + body_pos.size());
}

REGISTER_OBSERVATION(masked_mimic_body_rot_approx)
{
    // Approximation: use reference motion body rotations
    auto body_rot = State_MaskedMimic::motion->body_rot();
    return std::vector<float>(body_rot.data(), body_rot.data() + body_rot.size());
}

REGISTER_OBSERVATION(masked_mimic_pose_masks)
{
    // Return all 1s relative to future steps. Assuming 5 steps.
    return std::vector<float>(5, 1.0f);
}

REGISTER_OBSERVATION(masked_mimic_time_offsets)
{
    // Return time offsets for future steps. Assuming 5 steps.
    // dt = 0.02s
    float dt = 0.02f;
    std::vector<float> offsets;
    for(int i=1; i<=5; ++i) offsets.push_back(i * dt);
    return offsets;
}

REGISTER_OBSERVATION(historical_dof_pos)
{
    std::vector<float> hist;
    for(const auto& vec : State_MaskedMimic::history_dof_pos_) {
        hist.insert(hist.end(), vec.begin(), vec.end());
    }
    return hist;
}

REGISTER_OBSERVATION(historical_dof_vel)
{
    std::vector<float> hist;
    for(const auto& vec : State_MaskedMimic::history_dof_vel_) {
        hist.insert(hist.end(), vec.begin(), vec.end());
    }
    return hist;
}

REGISTER_OBSERVATION(historical_root_ang_vel)
{
    std::vector<float> hist;
    for(const auto& vec : State_MaskedMimic::history_root_ang_vel_) {
        hist.insert(hist.end(), vec.begin(), vec.end());
    }
    return hist;
}

REGISTER_OBSERVATION(historical_anchor_rot)
{
    std::vector<float> hist;
    for(const auto& vec : State_MaskedMimic::history_anchor_rot_) {
       hist.insert(hist.end(), vec.begin(), vec.end());
    }
    return hist;
}

// ALIASES for ONNX compatibility (keys in deploy.yaml must match ONNX input names)
REGISTER_OBSERVATION(current_state_anchor_rot) { 
    auto & asset = env->robot;
    auto data = asset->data.root_quat_w;
    return std::vector<float>{data.x(), data.y(), data.z(), data.w()};
}

REGISTER_OBSERVATION(current_state_dof_pos) {
    auto & asset = env->robot;
    std::vector<float> j_pos(asset->data.joint_pos.size());
    for(size_t i=0; i<asset->data.joint_pos.size(); i++) j_pos[i] = asset->data.joint_pos[i];
    // Map if needed
    if(!asset->data.joint_ids_map.empty()) {
        std::vector<float> mapped(asset->data.joint_ids_map.size());
        for(size_t i=0; i<asset->data.joint_ids_map.size(); i++) mapped[i] = asset->data.joint_pos[asset->data.joint_ids_map[i]];
        return mapped;
    }
    return j_pos;
}

REGISTER_OBSERVATION(current_state_dof_vel) {
    auto & asset = env->robot;
    std::vector<float> j_vel(asset->data.joint_vel.size());
    for(size_t i=0; i<asset->data.joint_vel.size(); i++) j_vel[i] = asset->data.joint_vel[i];
    // Map if needed
    if(!asset->data.joint_ids_map.empty()) {
        std::vector<float> mapped(asset->data.joint_ids_map.size());
        for(size_t i=0; i<asset->data.joint_ids_map.size(); i++) mapped[i] = asset->data.joint_vel[asset->data.joint_ids_map[i]];
        return mapped;
    }
    return j_vel;
}

REGISTER_OBSERVATION(current_state_rigid_body_pos) {
    // Alias for masked_mimic_body_pos_approx
    auto body_pos = State_MaskedMimic::motion->body_pos();
    return std::vector<float>(body_pos.data(), body_pos.data() + body_pos.size());
}

REGISTER_OBSERVATION(current_state_rigid_body_rot) {
    // Alias for masked_mimic_body_rot_approx
    auto body_rot = State_MaskedMimic::motion->body_rot();
    return std::vector<float>(body_rot.data(), body_rot.data() + body_rot.size());
}

REGISTER_OBSERVATION(current_state_root_local_ang_vel) {
    auto & asset = env->robot;
    auto data = asset->data.root_ang_vel_b;
    return std::vector<float>{data.x(), data.y(), data.z()};
}

REGISTER_OBSERVATION(historical_root_local_ang_vel) {
     std::vector<float> hist;
    for(const auto& vec : State_MaskedMimic::history_root_ang_vel_) {
        hist.insert(hist.end(), vec.begin(), vec.end());
    }
    return hist;
}

REGISTER_OBSERVATION(masked_mimic_target_bodies_masks) {
    // Alias for masked_mimic_body_masks
     int num_bodies = State_MaskedMimic::motion->body_positions[0].size() / 3;
    return std::vector<float>(num_bodies, 1.0f);
}

REGISTER_OBSERVATION(masked_mimic_target_poses_masks) {
    // Alias for masked_mimic_pose_masks
     return std::vector<float>(5, 1.0f);
}

REGISTER_OBSERVATION(previous_actions) {
     // Return zero for now or implement last action buffer
     // G1 29dof
     return std::vector<float>(29, 0.0f);
}

} // namespace mdp
} // namespace isaaclab
