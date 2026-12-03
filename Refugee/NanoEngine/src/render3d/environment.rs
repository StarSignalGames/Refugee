//! The environment: one HDR cube map that lights the PBR models and is drawn as the sky. Both read
//! this one map, so the background and the lighting always match.

use std::path::Path;
use std::rc::Rc;

use super::Result;
use crate::{Graphics, TexCube};

/// An environment: an HDR cube map (see [`TexCube::load`]) with a name. Pass it to
/// [`Frame3d::use_environment`](super::Frame3d::use_environment): that lights the frame with it
/// and enables the sky, which [`Frame3d::draw_sky`](super::Frame3d::draw_sky) then draws from the
/// same map.
pub struct Environment {
    name: String,
    cube: Rc<TexCube>,
}

impl Environment {
    /// Loads the environment in `folder` (six faces, or prefiltered mip folders; see
    /// [`TexCube::load`]). The name is the folder's name.
    pub fn load(gfx: &Graphics, folder: impl AsRef<Path>) -> Result<Self> {
        let folder = folder.as_ref();
        let name = folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        Ok(Self { name, cube: Rc::new(TexCube::load(gfx, folder)?) })
    }

    /// The environment's name (its folder's name).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The cube map, shared by the lighting and the sky.
    pub fn cube(&self) -> &Rc<TexCube> {
        &self.cube
    }
}
