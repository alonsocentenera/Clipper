mod commands;
mod models;
mod process;

use tauri::Manager;

use crate::commands::{
    cancel_pipeline, check_environment, delete_project, list_projects, open_folder, pick_video_file,
    rename_project, start_pipeline,
};
use crate::process::{resolve_repo_root, PipelineState};

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(PipelineState::default())
        .setup(|app| {
            let projects_dir = resolve_repo_root().join("proyectos");
            let _ = app
                .asset_protocol_scope()
                .allow_directory(&projects_dir, true);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            check_environment,
            list_projects,
            rename_project,
            delete_project,
            pick_video_file,
            open_folder,
            start_pipeline,
            cancel_pipeline,
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(|app_handle, event| {
        if let tauri::RunEvent::Exit = event {
            let _ = app_handle.state::<PipelineState>().cancel_active();
        }
    });
}
